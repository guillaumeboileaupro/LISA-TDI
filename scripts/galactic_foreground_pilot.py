# SPDX-License-Identifier: GPL-3.0-only
"""SGWB, noise, Galactic foreground and their mixture over one LISA orbit.

At four orbital epochs, independent draws of the three components share one
observation contract. Averaged Hann segment CSDs are compared with the
time-local model, with and without spectral leakage, and the change of
band power along the orbit is compared with the predicted modulation.

The foreground is a Gaussian, stationary-in-strain, unresolved sky: a
controlled f^-7/3 spectrum with a smooth cutoff, and an illustrative disc
and bulge intensity map. It is not a population synthesis, and no resolved
binary is modelled. Noise levels are illustrative.
"""
import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
from gw_core.contracts import FrequencyAxis, SampleAxis
from gw_core.periodogram import Observable, periodogram
from gw_core.spectral_provenance import EmpiricalSampling
from gw_core.stationary_fourier import FourierGeometry
from gw_core.time_varying_fourier import TimeVaryingFourierContract
from lisa_noise.directed_secondary import DirectedSecondaryNoise
from lisa_tdi.anisotropic_sky import AnisotropicSkyDraws, GALACTIC_TO_EQUATORIAL, power_weighted_sky
from lisa_tdi.channel_basis import xyz_to_aet_matrix
from lisa_tdi.michelson import static_michelson_transfer
from lisa_tdi.mixture import (MovingSecondaryProjector, ObservationComponent, ObservationMixture,
    SecondaryNoiseDraws)
from lisa_tdi.native_broadband import NativeGeometry
from lisa_tdi.optical_links import LINKS
from lisa_tdi.retarded import TabulatedDelays
from lisa_tdi.sky_response import gauss_legendre_sky, isotropic_xyz_response
from lisa_tdi.stochastic_sky import IsotropicSkyDraws, MovingSkyProjector
from directional_response_pilot import model_from_directory
from moving_arm_laser_pilot import EPOCH, HASHES
from moving_arm_secondary_pilot import levels

LATENT = SampleAxis(.5,8192)
LATENT_START = -2000.
SEGMENT = 256
OBS = SampleAxis(.05,2*SEGMENT)
BAND = (.0003,.006)
BINS = np.arange(3,26)
DAYS = (0,91,182,273)
CHANNELS = ("A","E","T")
NAMES = ("sgwb","secondary_noise","galactic_foreground","mixed")
SEEDS = (20270101,20270102,20270103)
# Illustrative map: kpc, bulge fraction and scales, not a fitted model.
MAP = dict(sun_kpc=8.2,bulge_fraction=.25,bulge_kpc=.5,disc_radius_kpc=2.5,disc_height_kpc=.3)
NODES,FINE_NODES = (8,12),(24,32)


def galactic_sky(latitudes,longitudes):
    """Line-of-sight density; 1/d^2 fluxes cancel the volume element."""
    def stretched(count,strength):
        s,w = np.polynomial.legendre.leggauss(count)
        return np.sinh(strength*s)/np.sinh(strength),w*strength*np.cosh(strength*s)/np.sinh(strength)
    (sb,wb),(l,wl) = stretched(latitudes,4.),stretched(longitudes,2.)
    sb,l = (x.ravel() for x in np.meshgrid(sb,np.pi*l,indexing="ij"))
    cb = np.sqrt(1-sb**2)
    n = np.column_stack((cb*np.cos(l),cb*np.sin(l),sb))
    s,w = np.polynomial.legendre.leggauss(400)
    p = n[:,None]*(15*(s+1))[:,None]-np.array([MAP["sun_kpc"],0,0])
    radius = np.hypot(p[...,0],p[...,1])
    density = (MAP["bulge_fraction"]*np.exp(-np.sum(p**2,axis=-1)/MAP["bulge_kpc"]**2)
               +(1-MAP["bulge_fraction"])*np.exp(-radius/MAP["disc_radius_kpc"])
                /np.cosh(p[...,2]/MAP["disc_height_kpc"])**2)
    return power_weighted_sky(n@GALACTIC_TO_EQUATORIAL.T,np.outer(wb,wl).ravel()*(density@w))


def leakage(f,df):
    """Expected Hann segment CSD weights of the latent modes, both signs."""
    fs = OBS.sample_rate_hz
    n = np.arange(SEGMENT)
    w = .5-.5*np.cos(2*np.pi*n/SEGMENT)
    centre = BINS*fs/SEGMENT
    def power(source):
        return abs(np.exp(-2j*np.pi*(centre[:,None]-source)[:,:,None]*n/fs)@w)**2
    return power(f)*df/(fs*np.sum(w**2)),power(-f)*df/(fs*np.sum(w**2))


def noise_expectation(projector,rotation):
    """Expected record CSD of the moving noise path, without random draws."""
    fs = OBS.sample_rate_hz
    n = np.arange(SEGMENT)
    w = .5-.5*np.cos(2*np.pi*n/SEGMENT)
    transform = np.exp(-2j*np.pi*BINS[:,None]*n/SEGMENT)*w/np.sqrt(fs*np.sum(w**2))
    modes = np.einsum("ax,txfd->tafd",rotation,projector.operator)*np.sqrt(projector.draws.integrated_weights)
    out = 0
    for start in (0,SEGMENT):
        for part in (modes.real,modes.imag):
            c = np.einsum("kt,tafd->kafd",transform,part[start:start+SEGMENT],optimize=True)
            out = out+np.einsum("kafd,kbfd->kab",c,c.conj(),optimize=True)
    return out


def segments(samples):
    axis = SampleAxis(OBS.sample_rate_hz,SEGMENT)
    return [periodogram(samples[i:i+SEGMENT],axis,CHANNELS,Observable.FRACTIONAL_FREQUENCY,
                        window="hann").spectrum.values[BINS] for i in (0,SEGMENT)]


def scaled(value,reference):
    d = np.sqrt(np.einsum("kaa->ka",reference).real)
    return abs(value-reference)/d[:,:,None]/d[:,None,:]


def run(directory,realizations,workers):
    started = time.perf_counter()
    orbits = model_from_directory(directory)
    paths = [directory/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j+1}.oem" for j in range(3)]
    native = NativeGeometry.from_esa_oem(paths,epoch_tcb=EPOCH,expected_sha256=HASHES)
    rotation = xyz_to_aet_matrix()
    f = np.fft.rfftfreq(LATENT.sample_count,1/LATENT.sample_rate_hz)
    active = (f>=BAND[0])&(f<=BAND[1])
    fa = f[active]
    psd = {name:np.zeros_like(f) for name in ("sgwb","galactic_foreground")}
    psd["sgwb"][active] = 1e-40*(fa/.01)**-3
    psd["galactic_foreground"][active] = 3e-37*(fa/.001)**(-7/3)*.5*(1-np.tanh((fa-.002)/.0005))
    drivers = np.zeros((len(f),12))
    noise_model = DirectedSecondaryNoise(levels())
    axis = FrequencyAxis(tuple(fa))
    cuts = dict(low_cut_hz=BAND[0],high_cut_hz=BAND[1],backend="rust",workers=workers)
    tm,oms = noise_model.driver_psds(axis,**cuts)
    drivers[active] = np.column_stack((oms,tm))
    maps = {"sgwb":gauss_legendre_sky(4,8),"galactic_foreground":galactic_sky(*NODES)}
    middle = np.array(DAYS)*86400.+OBS.sample_count/OBS.sample_rate_hz/2

    def response(sky,frequencies,times=middle):
        r = isotropic_xyz_response(times,frequencies,geometry=orbits,sky=sky,generation=2)
        return np.einsum("ax,tfxy,by->tfab",rotation,r,rotation,optimize=True)
    local = {name:response(maps[name],fa)*psd[name][active,None,None] for name in maps}
    tables,local["secondary_noise"] = [],[]
    for day,t in zip(DAYS,middle):
        grid = np.arange(-1000.,OBS.sample_count/OBS.sample_rate_hz+100.,20.)
        table = orbits.tabulate(day*86400.+grid)
        tables.append(TabulatedDelays(grid,table.light_times_s,table.light_time_rates))
        tau = orbits.tabulate(np.array([t,t+1])).light_times_s[0]
        w = rotation@static_michelson_transfer(fa,tau,generation=2)
        links = noise_model.static_link_spectrum(axis,tau,**cuts).values
        local["secondary_noise"].append(w@links@w.conj().swapaxes(1,2))
    local["secondary_noise"] = np.array(local["secondary_noise"])
    local["mixed"] = sum(local[name] for name in NAMES[:3])
    plus,minus = leakage(fa,LATENT.sample_rate_hz/LATENT.sample_count)
    expected = {k:np.einsum("kf,tfab->tkab",plus,v)+np.einsum("kf,tfab->tkab",minus,v.conj())
                for k,v in local.items()}
    centre = BINS*OBS.sample_rate_hz/SEGMENT
    nearest = {k:np.stack([np.interp(centre,fa,v[t,:,a,b].real)+1j*np.interp(centre,fa,v[t,:,a,b].imag)
                          for t in range(len(DAYS)) for a in range(3) for b in range(3)],axis=1)
                 .reshape(len(BINS),len(DAYS),3,3).swapaxes(0,1) for k,v in local.items()}
    # Discrete sky error, on the probe frequencies, against the finer map.
    probe = np.array([.0005,.001,.003,.005])
    fine,coarse = (response(galactic_sky(*n),probe) for n in (FINE_NODES,NODES))
    sky_error = float(max(np.max(scaled(c,r)) for c,r in zip(coarse,fine)))

    totals = {k:np.zeros_like(v) for k,v in expected.items()}
    # Whitened A+E band power per record, against the orbit-averaged model.
    reference = {k:np.einsum("tkaa->ka",v).real/len(DAYS) for k,v in expected.items()}
    band_power = {k:np.zeros((len(DAYS),realizations)) for k in NAMES}
    noise_model_error = 0.
    for e,day in enumerate(DAYS):
        geometry = FourierGeometry(EmpiricalSampling(OBS,SEGMENT,0,2,0,"hann",True),tuple(int(b) for b in BINS))
        obs = TimeVaryingFourierContract(geometry,CHANNELS,Observable.FRACTIONAL_FREQUENCY,
            tuple(f"{c}-FF-orthonormal" for c in CHANNELS),f"ESA-CReMA-TCB-{EPOCH}+{day}d",0,
            "zero-mean Gaussian backgrounds and reduced secondary noise")
        start = day*86400.
        sources = {}
        for name,kind,seed in (("sgwb",IsotropicSkyDraws,SEEDS[0]),
                               ("galactic_foreground",AnisotropicSkyDraws,SEEDS[2])):
            plan = kind(LATENT,start+LATENT_START,psd[name],maps[name],seed)
            sources[name] = plan,MovingSkyProjector(plan,geometry=native,observation_axis=OBS,
                observation_start_s=start,generation=2,workers=workers,max_geometry_bytes=64*1024**2)
        plan = SecondaryNoiseDraws(LATENT,LATENT_START,drivers,SEEDS[1])
        sources["secondary_noise"] = plan,MovingSecondaryProjector(plan,delays=tables[e],
            observation_axis=OBS,observation_start_s=0.,generation=2,max_operator_bytes=100_000_000)
        noise_model_error = max(noise_model_error,float(np.max(scaled(
            noise_expectation(sources["secondary_noise"][1],rotation),expected["secondary_noise"][e]))))
        for r in range(realizations):
            identity = e*realizations+r
            mixture = ObservationMixture([ObservationComponent(name,obs,
                sources[name][1].draw_xyz(identity)@rotation.T,sources[name][0].manifest(identity))
                for name in NAMES[:3]])
            records = dict(zip(NAMES,[c.samples for c in mixture.components]+[mixture.samples]))
            for name,x in records.items():
                p = np.mean(segments(x),axis=0)
                totals[name][e] += p/realizations
                auto = np.einsum("kaa->ka",p).real/reference[name]
                band_power[name][e,r] = np.mean(auto[:,:2])
            if e==0 and r==0:
                manifest = mixture.manifest()

    csd,modulation = {},{}
    sampling = 1/np.sqrt(2*realizations)
    for name in NAMES:
        error = np.array([scaled(a,b) for a,b in zip(totals[name],expected[name])])
        bias = np.array([scaled(a,b) for a,b in zip(nearest[name],expected[name])])
        csd[name] = dict(rms_error=float(np.sqrt(np.mean(error**2))),max_error=float(error.max()),
            rms_error_over_sampling_error=float(np.sqrt(np.mean(error**2))/sampling),
            leakage_max_scaled=float(bias.max()),leakage_rms_scaled=float(np.sqrt(np.mean(bias**2))))
        predicted = np.array([np.mean((np.einsum("kaa->ka",x).real/reference[name])[:,:2])
                              for x in expected[name]])
        mean = band_power[name].mean(axis=1)
        sigma = band_power[name].std(axis=1,ddof=1)/np.sqrt(realizations)
        weight = 1/sigma**2
        flat = np.sum(weight*mean)/np.sum(weight)
        modulation[name] = dict(predicted=predicted.tolist(),measured=mean.tolist(),sigma=sigma.tolist(),
            max_deviation_sigma=float(np.max(abs(mean-predicted)/sigma)),
            stationary_chi2_3dof=float(np.sum(weight*(mean-flat)**2)),
            predicted_chi2_4dof=float(np.sum(weight*(mean-predicted)**2)))
    year = np.arange(0,361,15)*86400.
    curve = np.einsum("tfaa->tfa",response(maps["galactic_foreground"],np.array([.001]),year)).real[:,0]
    curve = curve/curve.mean(axis=0)

    assert sky_error<.02
    assert noise_model_error<1e-3
    for name in NAMES:
        assert .8<csd[name]["rms_error_over_sampling_error"]<1.25,(name,csd[name])
        assert modulation[name]["max_deviation_sigma"]<5
    assert modulation["galactic_foreground"]["stationary_chi2_3dof"]>50
    return dict(source="ESA CReMA 2.0 MIDA -20 deg",source_sha256=list(HASHES),epoch_tcb=EPOCH,
        days=list(DAYS),realizations_per_epoch=realizations,segment_s=SEGMENT/OBS.sample_rate_hz,
        segments_per_record=2,bins=BINS.tolist(),bin_width_hz=OBS.sample_rate_hz/SEGMENT,
        galactic_map=MAP,galactic_nodes=len(maps["galactic_foreground"].k),
        galactic_node_max_scaled_error=sky_error,
        noise_moving_expectation_vs_time_local_max_scaled_error=noise_model_error,csd=csd,band_power_AE=modulation,
        foreground_modulation_1mHz=dict(days=(year/86400).tolist(),A=curve[:,0].tolist(),
            E=curve[:,1].tolist()),
        first_mixture_manifest=manifest,runtime_s=time.perf_counter()-started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    parser.add_argument("--realizations",type=int,default=32)
    parser.add_argument("--workers",type=int,default=4)
    a = parser.parse_args()
    print(json.dumps(run(a.orbit_directory,a.realizations,a.workers),indent=2))
