#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Bounded independent SGWB draws: frozen exact and moving CReMA segments."""
import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np

from gw_core.contracts import SampleAxis
from gw_core.periodogram import Observable, periodogram
from lisa_tdi.channel_basis import xyz_to_aet_matrix
from lisa_tdi.native_broadband import NativeGeometry
from lisa_tdi.sky_response import gauss_legendre_sky, isotropic_xyz_response
from lisa_tdi.stochastic_sky import IsotropicSkyDraws, FrozenSkyProjector, MovingSkyProjector
from directional_response_pilot import model_from_directory
from moving_arm_laser_pilot import EPOCH, HASHES


def expected_boxcar_csd(source_f, source_csd, df_source, observation_axis):
    """Exact finite-record expected CSD of a real periodic frozen process.

    Inputs include positive interior latent modes only. The positive and
    conjugated negative modes both leak into the shorter FFT. Do not equate
    the diagonal of an instantaneous local CSD with a short periodogram.
    """
    fs,n=observation_axis.sample_rate_hz,observation_axis.sample_count
    f=np.fft.rfftfreq(n,1/fs)
    def window_squared(delta):
        x=(delta/fs+.5)%1-.5
        return (n*np.sinc(n*x)/np.sinc(x))**2
    plus=window_squared(source_f[None,:]-f[:,None])
    minus=window_squared(-source_f[None,:]-f[:,None])
    result=df_source/2*(np.einsum("kf,fij->kij",plus,source_csd)
                         +np.einsum("kf,fij->kij",minus,source_csd.conj()))
    weights=np.full(len(f),2/(fs*n))
    weights[0]=1/(fs*n)
    if n%2==0:
        weights[-1]=1/(fs*n)
    return result*weights[:,None,None]


def check_window_oracle():
    """Independent small direct DFT factorization, including complex phase."""
    source_f=np.array([.07,.13])
    factors=np.array([[1.,2j,.3+.2j],[.1j,1.3,-.2j]])
    csd=factors[:,:,None]*factors[:,None,:].conj()
    axis=SampleAxis(.5,11)
    df=.01
    calculated=expected_boxcar_csd(source_f,csd,df,axis)
    expected=np.zeros_like(calculated)
    t=np.arange(axis.sample_count)/axis.sample_rate_hz
    # h = sqrt(df) Re(factor * (a+i b) * exp(i omega t)).
    # The two real standard normals per positive mode yield independent
    # deterministic basis vectors whose outer products sum to the expectation.
    for frequency,factor in zip(source_f,factors):
        harmonic=np.exp(2j*np.pi*t[:,None]*frequency)*factor
        for z in (1,1j):
            values=np.sqrt(df)*(z*harmonic).real
            direct=np.exp(-2j*np.pi*np.fft.rfftfreq(axis.sample_count,1/axis.sample_rate_hz)[:,None]*t)@values
            expected+=direct[:,:,None]*direct[:,None,:].conj()
    weights=np.full(len(expected),2/(axis.sample_rate_hz*axis.sample_count))
    weights[0]/=2
    expected*=weights[:,None,None]
    np.testing.assert_allclose(calculated,expected,rtol=2e-13,atol=2e-14)

def errors(empirical,model):
    auto=np.diagonal(model,axis1=-2,axis2=-1).real
    scale=np.sqrt(auto[:,:,None]*auto[:,None,:])
    relative=np.divide(abs(empirical-model),scale,out=np.zeros_like(scale),where=scale>0)
    return dict(max_auto_scaled=float(np.max(relative)),
                rms_auto_scaled=float(np.sqrt(np.mean(relative**2))),
                integrated_trace_ratio=float(np.trace(empirical,axis1=1,axis2=2).real.sum()
                                             /np.trace(model,axis1=1,axis2=2).real.sum()))


def run(directory):
    start=time.perf_counter()
    check_window_oracle()
    sky=gauss_legendre_sky(4,8)
    latent=SampleAxis(4.,8192)
    obs=SampleAxis(.5,256)
    f=np.fft.rfftfreq(latent.sample_count,1/latent.sample_rate_hz)
    band=(.004,.07)
    psd=np.zeros_like(f)
    active=(f>=band[0])&(f<=band[1])
    # Controlled strain power law equivalent to flat Omega on this band.
    # No claim about the cosmological amplitude or the mission's full sky.
    psd[active]=1e-40*(f[active]/.01)**-3
    plan=IsotropicSkyDraws(latent,-900.,psd,sky,root_seed=20261229)
    reference=model_from_directory(directory)
    paths=[directory/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j+1}.oem"
           for j in range(3)]
    geometry=NativeGeometry.from_esa_oem(paths,epoch_tcb=EPOCH,expected_sha256=HASHES)
    frozen=FrozenSkyProjector(plan,geometry=geometry,epoch_s=0.,generation=2,workers=4,
                              max_transfer_bytes=32*1024**2,max_latent_bytes=32*1024**2)
    moving=MovingSkyProjector(plan,geometry=geometry,observation_axis=obs,
        observation_start_s=0.,generation=2,workers=4,max_geometry_bytes=32*1024**2)

    # Independent sky-quadrature response: absolute origin phase cancels in
    # F F^H, but is retained in each individual latent-mode projection.
    rotation=xyz_to_aet_matrix()
    r=isotropic_xyz_response([0.],f[active],geometry=reference,sky=sky,generation=2)[0]
    model=(rotation@r@rotation.T)*psd[active,None,None]
    window_model=expected_boxcar_csd(f[active],model,latent.sample_rate_hz/latent.sample_count,obs)
    full_total=np.zeros_like(model)
    frozen_window=np.zeros_like(window_model)
    moving_window=np.zeros_like(window_model)
    moving_time_errors=[]
    n_frozen,n_moving=256,48
    source_indices=np.rint((moving.times_s-plan.strain_start_s)*latent.sample_rate_hz).astype(int)
    np.testing.assert_allclose(plan.strain_start_s+source_indices/latent.sample_rate_hz,
                               moving.times_s,rtol=0,atol=1e-12)
    worker_check=frozen.draw_fourier(0,workers=1)
    np.testing.assert_array_equal(worker_check.view(np.uint64),frozen.draw_fourier(0,workers=4).view(np.uint64))
    static_started=time.perf_counter()
    for realization in range(n_frozen):
        coeff=frozen.draw_fourier(realization,workers=1)@rotation.T
        pos=coeff[active]
        full_total+=pos[:,:,None]*pos[:,None,:].conj()
        if realization<n_moving:
            y=np.fft.irfft(coeff,n=latent.sample_count,axis=0)[source_indices]
            p=periodogram(y,obs,("A","E","T"),Observable.FRACTIONAL_FREQUENCY,window="boxcar")
            np.testing.assert_allclose(np.diagonal(p.spectrum.values,axis1=1,axis2=2).real.sum(axis=0)
                                       *p.frequency_resolution_hz,np.mean(y*y,axis=0),rtol=2e-12)
            frozen_window+=p.spectrum.values
    frozen_s=time.perf_counter()-static_started
    moving_started=time.perf_counter()
    for realization in range(n_moving):
        y=moving.draw_xyz(realization,workers=4)@rotation.T
        fixed=frozen.draw_time_series(realization,workers=1)[source_indices]@rotation.T
        moving_time_errors.append((np.linalg.norm(y-fixed,axis=0)/np.linalg.norm(fixed,axis=0)).tolist())
        if realization==0:
            check=moving.draw_xyz(realization,workers=1)@rotation.T
            np.testing.assert_array_equal(y.view(np.uint64),check.view(np.uint64))
        p=periodogram(y,obs,("A","E","T"),Observable.FRACTIONAL_FREQUENCY,window="boxcar")
        np.testing.assert_allclose(np.diagonal(p.spectrum.values,axis1=1,axis2=2).real.sum(axis=0)
                                   *p.frequency_resolution_hz,np.mean(y*y,axis=0),rtol=2e-12)
        moving_window+=p.spectrum.values
    moving_s=time.perf_counter()-moving_started

    empirical=full_total*2/(n_frozen*latent.sample_rate_hz*latent.sample_count)
    full_error=errors(empirical,model)
    obs_f=np.fft.rfftfreq(obs.sample_count,1/obs.sample_rate_hz)
    use=(obs_f>=band[0])&(obs_f<=band[1])
    fixed_error=errors((frozen_window/n_moving)[use],window_model[use])
    moving_error=errors((moving_window/n_moving)[use],window_model[use])
    # Compare moving and frozen with the very same independent sky draws.
    # Finite-sample uncertainty does not contaminate the paired difference.
    paired_error=errors((moving_window/n_moving)[use],(frozen_window/n_moving)[use])
    assert full_error["max_auto_scaled"]<.4
    assert full_error["rms_auto_scaled"]<.12
    assert fixed_error["max_auto_scaled"]<.9 and fixed_error["rms_auto_scaled"]<.24
    assert moving_error["max_auto_scaled"]<.9 and moving_error["rms_auto_scaled"]<.24
    assert paired_error["rms_auto_scaled"]<.02
    return dict(geometry="ESA CReMA 2.0 MIDA -20 deg heliocentric Euclidean",
        source_sha256=list(HASHES),epoch_tcb=EPOCH,epoch_s=0.,tdi_generation=2,
        latent_manifest=plan.manifest(0),realization_ids_frozen=[0,n_frozen-1],
        realization_ids_moving=[0,n_moving-1],quadrature_mu=4,quadrature_phi=8,
        latent_active_bins=int(active.sum()),latent_band_hz=list(band),
        observation_axis=dict(samples=obs.sample_count,fs_hz=obs.sample_rate_hz,start_s=0.),
        source_support_bounds_s=list(moving.support_bounds_s),
        geometry_cache_bytes=moving.geometry_bytes,transfer_cache_bytes=frozen.transfer.transfer_bytes,
        frozen_exact_grid_error=full_error,frozen_window_error=fixed_error,moving_window_error=moving_error,
        paired_moving_frozen_csd_error=paired_error,
        paired_moving_frozen_max_relative_rms_aet=np.max(moving_time_errors,axis=0).tolist(),
        independence="realization IDs distinct; paired stationary/moving share the same latent draws",
        statistical_note="errors are normalized by auto powers; frequency bins in finite-window records are not independent",
        frozen_ensemble_s=frozen_s,moving_ensemble_s=moving_s,
        whole_pilot_s=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        limit="finite quadrature and one short orbital segment; no globally stationary moving-arm PSD, foregrounds or source separation")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    print(json.dumps(run(parser.parse_args().orbit_directory),indent=2))
