# SPDX-License-Identifier: GPL-3.0-only
"""SGWB-only, noise-only and mixed observations on one short CReMA record.

Independent sky and OMS/TM draws pass through the same moving geometry and
share one observation contract. Exact finite-record covariances of both
components come from their harmonic operators; the noise one is also checked
against the native spectral kernel. Reported:
- ensemble consistency of the three observations with those covariances;
- the size of signal-noise cross terms in a single finite record;
- the likelihood lost by covariances frozen at one epoch, by reusing an old
  one, and by neglecting correlations between segments or between bins.

Illustrative noise levels, controlled f^-3 strain, 4 x 8 sky quadrature and
one 512 s record: this qualifies the composition, not a mission sensitivity.
"""
import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
from gw_core.contracts import FrequencyAxis, SampleAxis
from gw_core.periodogram import Observable
from gw_core.spectral_provenance import EmpiricalSampling
from gw_core.stationary_fourier import FourierGeometry
from gw_core.time_varying_fourier import TimeVaryingFourierContract, observe_time_varying_fourier
from lisa_noise.directed_secondary import DirectedSecondaryNoise
from lisa_tdi.channel_basis import xyz_to_aet_matrix
from lisa_tdi.mixture import (MovingSecondaryProjector, ObservationComponent, ObservationMixture,
    SecondaryNoiseDraws, cross_power_std, gaussian_divergence)
from lisa_tdi.native_broadband import NativeGeometry
from lisa_tdi.retarded import TabulatedDelays
from lisa_tdi.sky_response import gauss_legendre_sky
from lisa_tdi.spectral_secondary import spectral_secondary_model
from lisa_tdi.stochastic_sky import FrozenSkyTransfer, IsotropicSkyDraws, MovingSkyProjector
from directional_response_pilot import model_from_directory
from moving_arm_laser_pilot import EPOCH, HASHES
from moving_arm_secondary_pilot import levels

LATENT = SampleAxis(4.,8192)
LATENT_START = -900.
OBS = SampleAxis(.5,256)
BAND = (.004,.07)
BINS = tuple(range(3,16))
SEED = 20261231
CHANNELS = ("A","E","T")
BUDGET = dict(max_working_bytes=500_000_000,max_terms=10_000_000_000)
MIDDLE = OBS.sample_count/OBS.sample_rate_hz/2
STALE_DAYS = (.01,.1,1.,7.,30.)
MIXTURES = ("sgwb","noise","mixed")


def observation():
    # Overlapping Hann segments with contiguous bins would hold more
    # coordinates than the band has modes: an exactly singular covariance.
    geometry = FourierGeometry(EmpiricalSampling(OBS,128,0,2,0,"hann",True),BINS)
    return TimeVaryingFourierContract(geometry,CHANNELS,Observable.FRACTIONAL_FREQUENCY,
        tuple(f"{c}-FF-orthonormal" for c in CHANNELS),f"ESA-CReMA-TCB-{EPOCH}",0,
        "zero-mean Gaussian isotropic background and reduced secondary noise")


def fourier(samples,obs):
    return observe_time_varying_fourier(np.ascontiguousarray(samples),obs,**BUDGET).coefficients


def projection(obs):
    """Coordinates of unit impulses: (coordinate, time, channel)."""
    out = np.empty((obs.dimension,OBS.sample_count,3))
    for t in range(OBS.sample_count):
        for c in range(3):
            x = np.zeros((OBS.sample_count,3))
            x[t,c] = 1.
            out[:,t,c] = fourier(x,obs)
    return out


def delay_table(orbits,epoch_s):
    t = np.arange(-1000.,701.,20.)
    model = orbits.tabulate(epoch_s+t)
    return TabulatedDelays(t,model.light_times_s,model.light_time_rates)


def noise_covariance(draws,table,obs):
    f = draws.frequencies_hz[draws.active]
    return spectral_secondary_model(obs,table,f,draws.integrated_weights,grid_zero_s=0.,
        generation=2,model_id="reduced-secondary",spectral_measure_id="latent rFFT grid",**BUDGET).covariance


def frozen_table(orbits,epoch_s):
    tau = orbits.tabulate(np.array([epoch_s,epoch_s+1.])).light_times_s[0]
    return TabulatedDelays(np.array([-1000.,700.]),np.tile(tau,(2,1)),np.zeros((2,6)))


class SkyOperator:
    """Harmonic response of every (frequency, node, polarization) mode."""
    def __init__(self,plan,geometry,impulse,workers):
        self.plan,self.geometry,self.workers = plan,geometry,workers
        self.impulse = np.einsum("ntc,cx->ntx",impulse,xyz_to_aet_matrix())
        self.active = np.flatnonzero(plan.total_strain_psd>0)
        self.f = plan._f[self.active]
        df = plan.sample_axis.sample_rate_hz/plan.sample_axis.sample_count
        self.amplitude = np.sqrt(plan.total_strain_psd[self.active]*df)
        self.times = np.arange(OBS.sample_count)/OBS.sample_rate_hz
        self.carrier = np.exp(2j*np.pi*self.times[:,None]*self.f)

    def transfer(self,epoch_s):
        """(frequency, node*2, XYZ) with node weights, without carrier."""
        nodes = len(self.plan.sky.k)
        t = FrozenSkyTransfer(self.f,geometry=self.geometry,epoch_s=float(epoch_s),sky=self.plan.sky,
                              generation=2,workers=self.workers,max_transfer_bytes=32*1024**2)
        out = np.empty((len(self.f),2*nodes,3),complex)
        for m in range(2*nodes):
            unit = np.zeros((len(self.f),nodes,2),complex)
            unit[:,m//2,m%2] = np.sqrt(self.plan.sky.weights[m//2]/(8*np.pi))
            out[:,m] = t.project(unit)
        return out

    def moving(self):
        return np.stack([self.transfer(t) for t in self.times])

    def covariance(self,response):
        """response: (time, f, mode, XYZ), or without time if frozen."""
        path = "ntx,tf,fmx->nfm" if response.ndim==3 else "ntx,tf,tfmx->nfm"
        b = np.einsum(path,self.impulse,self.carrier,response,optimize=True)
        b = (b*self.amplitude[:,None]).reshape(len(b),-1)
        return b.real@b.real.T+b.imag@b.imag.T


def scaled_error(value,reference):
    scale = np.sqrt(np.diag(reference))
    return float(np.max(abs(value-reference)/scale/scale[:,None]))


def rows(obs,channel,segments=None):
    return np.array([i for i,(s,c,_,_) in enumerate(obs.row_labels)
                     if c==channel and (segments is None or s in segments)])


def keep(covariance,obs,same):
    labels = obs.row_labels
    mask = np.array([[same(a,b) for b in labels] for a in labels])
    return np.where(mask,covariance,0.)


def mix(signal,noise):
    return dict(zip(MIXTURES,(signal,noise,signal+noise)))


def divergences(truth,model):
    return {k:gaussian_divergence(truth[k],model[k]) for k in MIXTURES}


def cross_terms(signal,noise,obs):
    out = {}
    for channel in CHANNELS:
        for label,segments in (("one_segment",(0,)),("two_segments",None)):
            r = rows(obs,channel,segments)
            s,n = np.diag(signal)[r].sum(),np.diag(noise)[r].sum()
            std = cross_power_std(signal,noise,r)
            # Fluctuation of the noise power itself, for comparison.
            own = np.sqrt(2*np.sum(noise[np.ix_(r,r)]**2))
            out[f"{channel}_{label}"] = dict(signal_over_noise_power=s/n,
                cross_std_over_signal=std/s,noise_std_over_signal=own/s)
    return out


def run(directory,realizations,workers):
    started = time.perf_counter()
    obs = observation()
    orbits = model_from_directory(directory)
    paths = [directory/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j+1}.oem" for j in range(3)]
    geometry = NativeGeometry.from_esa_oem(paths,epoch_tcb=EPOCH,expected_sha256=HASHES)
    f = np.fft.rfftfreq(LATENT.sample_count,1/LATENT.sample_rate_hz)
    active = (f>=BAND[0])&(f<=BAND[1])
    strain = np.zeros_like(f)
    strain[active] = 1e-40*(f[active]/.01)**-3
    sky = IsotropicSkyDraws(LATENT,LATENT_START,strain,gauss_legendre_sky(4,8),SEED)
    drivers = np.zeros((len(f),12))
    tm,oms = DirectedSecondaryNoise(levels()).driver_psds(FrequencyAxis(tuple(f[active])),
        low_cut_hz=BAND[0],high_cut_hz=BAND[1],backend="rust",workers=workers)
    drivers[active] = np.column_stack((oms,tm))
    noise = SecondaryNoiseDraws(LATENT,LATENT_START,drivers,SEED)

    rotation = xyz_to_aet_matrix()
    table = delay_table(orbits,0.)
    noise_path = MovingSecondaryProjector(noise,delays=table,observation_axis=OBS,observation_start_s=0.,
                                          generation=2,max_operator_bytes=100_000_000)
    sky_path = MovingSkyProjector(sky,geometry=geometry,observation_axis=OBS,observation_start_s=0.,
                                  generation=2,workers=workers,max_geometry_bytes=32*1024**2)
    impulse = projection(obs)
    b = np.einsum("ntc,cx,txfa->nfa",impulse,rotation,noise_path.operator,optimize=True)
    b = (b*np.sqrt(noise.integrated_weights)).reshape(len(b),-1)
    noise_cov = b.real@b.real.T+b.imag@b.imag.T
    kernel_error = scaled_error(noise_covariance(noise,table,obs),noise_cov)
    operator = SkyOperator(sky,geometry,impulse,workers)
    moving = operator.moving()
    truth = mix(operator.covariance(moving),noise_cov)
    operator_s = time.perf_counter()-started

    factors = {k:np.linalg.cholesky(v/np.sqrt(np.outer(np.diag(v),np.diag(v)))) for k,v in truth.items()}
    chi = {k:[] for k in MIXTURES}
    cross = {c:[] for c in CHANNELS}
    path_error,sum_error = [],0.
    for r in range(realizations):
        parts = [ObservationComponent(name,obs,path.draw_xyz(r)@rotation.T,plan.manifest(r))
                 for name,path,plan in (("sgwb",sky_path,sky),("secondary_noise",noise_path,noise))]
        mixture = ObservationMixture(parts)
        y = dict(zip(MIXTURES,(fourier(x,obs) for x in (parts[0].samples,parts[1].samples,mixture.samples))))
        sum_error = max(sum_error,float(np.max(abs(y["mixed"]-y["sgwb"]-y["noise"])
                                                /np.sqrt(np.diag(truth["mixed"])))))
        for k in MIXTURES:
            chi[k].append(float(np.sum(np.linalg.solve(factors[k],y[k]/np.sqrt(np.diag(truth[k])))**2)))
        for c in CHANNELS:
            i = rows(obs,c)
            cross[c].append(np.sum(y["mixed"][i]**2-y["sgwb"][i]**2-y["noise"][i]**2))
        if r<4:
            # Same latent sky draw through the harmonic operator.
            c = np.stack([sky.draw_node(r,d)[operator.active] for d in range(len(sky.sky.k))],axis=1)
            c = c/np.sqrt(sky.sky.weights/(8*np.pi))[:,None]*2/LATENT.sample_count
            c = c.reshape(len(c),-1)*np.exp(-2j*np.pi*operator.f*LATENT_START)[:,None]
            x = np.einsum("tf,tfmx,fm->tx",operator.carrier,moving,c,optimize=True).real@rotation.T
            path_error.append(np.sqrt(np.mean((x-parts[0].samples)**2,axis=0)/np.mean(x**2,axis=0)))
        if r==0:
            manifest = mixture.manifest()
    n = obs.dimension
    ensemble = {k:dict(mean_chi2_over_dimension=float(np.mean(v)/n),
        deviation_sigma=float((np.mean(v)-n)/np.sqrt(2*n/realizations))) for k,v in chi.items()}
    predicted = {c:cross_power_std(truth["sgwb"],truth["noise"],rows(obs,c)) for c in CHANNELS}
    cross_check = {c:dict(mean_sigma=float(np.mean(v)/predicted[c]*np.sqrt(realizations)),
        std_over_predicted=float(np.std(v)/predicted[c])) for c,v in cross.items()}

    def frozen(epoch_s):
        # The epoch transfer keeps the origin phase; it cancels per mode here.
        return mix(operator.covariance(operator.transfer(epoch_s)),
                   noise_covariance(noise,frozen_table(orbits,epoch_s),obs))
    limits = {"frozen_at_record_centre":divergences(truth,frozen(MIDDLE))}
    for day in STALE_DAYS:
        limits[f"frozen_{day:g}_days_later"] = divergences(truth,frozen(MIDDLE+day*86400))
    for name,same in (("independent_segments",lambda a,b:a[0]==b[0]),
                      ("independent_segments_and_bins",lambda a,b:a[0]==b[0] and a[2]==b[2])):
        limits[name] = divergences(truth,{k:keep(v,obs,same) for k,v in truth.items()})

    assert kernel_error<1e-9
    assert sum_error<1e-10
    assert all(abs(v["deviation_sigma"])<5 for v in ensemble.values())
    assert all(abs(v["mean_sigma"])<5 and abs(v["std_over_predicted"]-1)<5/np.sqrt(realizations)
               for v in cross_check.values())
    return dict(source="ESA CReMA 2.0 MIDA -20 deg",source_sha256=list(HASHES),epoch_tcb=EPOCH,
        dimension=n,bins=list(BINS),segment_samples=128,segments=2,realizations=realizations,
        noise_operator_vs_native_kernel_max_scaled_error=kernel_error,
        sky_time_path_vs_harmonic_operator_max_relative_rms_AET=np.max(path_error,axis=0).tolist(),
        mixture_sum_max_scaled_error=sum_error,ensemble=ensemble,
        cross_terms=cross_terms(truth["sgwb"],truth["noise"],obs),cross_term_ensemble=cross_check,
        divergence_nats=limits,first_mixture_manifest=manifest,operator_s=operator_s,
        runtime_s=time.perf_counter()-started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    parser.add_argument("--realizations",type=int,default=64)
    parser.add_argument("--workers",type=int,default=4)
    a = parser.parse_args()
    print(json.dumps(run(a.orbit_directory,a.realizations,a.workers),indent=2))
