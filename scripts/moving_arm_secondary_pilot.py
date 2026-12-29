# SPDX-License-Identifier: GPL-3.0-only
"""Controlled moving-arm secondary-noise experiment with differentiated delays.

Uses the reduced Hartwig et al. link model (arXiv:2303.15929 Eqs. 2.18-2.22)
extended by propagating fractional-frequency phase derivatives. The
unequal illustrative levels are from Eq. 3.1, not measured noise.
No optical-bench, telescope, clock, ranging, or GW signal yet.
"""
import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np

from gw_core.contracts import FrequencyAxis, SampleAxis
from gw_core.periodogram import Observable, periodogram
from lisa_noise.directed_secondary import DirectedSecondaryNoise, REVERSE, combine_secondary_measurements
from lisa_noise.fractional_frequency import FractionalFrequencyNoise
from lisa_tdi.channel_basis import xyz_to_aet_matrix
from lisa_tdi.ephemeris import GeometricDelays, read_esa_oem
from lisa_tdi.michelson import Measurement, michelson_xyz, static_michelson_transfer
from lisa_tdi.optical_links import LINKS
from lisa_tdi.retarded import TabulatedDelays
from moving_arm_laser_pilot import EPOCH, FS, HASHES, N, FourierEnsemble, LaserEnsemble, rms

BAND = (.001,.08)


def levels():
    # Paper's receiver-first order: 12,23,31,21,32,13.
    labels = ("12","23","31","21","32","13")
    acceleration = (3.61,3.02,2.87,3.43,2.65,3.45)
    displacement = (14.,16.93,9.43,21.55,17.04,20.83)
    lookup = dict(zip(labels,zip(acceleration,displacement)))
    return tuple(FractionalFrequencyNoise(lookup[x[::-1]][0]*1e-15,
                                          lookup[x[::-1]][1]*1e-12) for x in LINKS)


def run(directory: Path, *, return_arrays=False, noise_backend='rust', noise_workers=1):
    started = time.perf_counter()
    model = GeometricDelays(tuple(read_esa_oem(
        directory/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j+1}.oem",
        epoch_tcb=EPOCH,expected_sha256=digest) for j,digest in enumerate(HASHES)))
    t = np.arange(N)/FS
    f = np.fft.rfftfreq(N,1/FS)
    axis = FrequencyAxis(tuple(f))
    mask_f = (f>=BAND[0])&(f<=BAND[1])
    physical = DirectedSecondaryNoise(levels())
    noise_args = dict(low_cut_hz=BAND[0], high_cut_hz=BAND[1])
    tm,oms = physical.driver_psds(axis,backend=noise_backend,workers=noise_workers,**noise_args)
    driver_error = None
    if noise_backend == "rust":
        ref_tm,ref_oms = physical.driver_psds(axis,backend="python",**noise_args)
        errors = []
        for native,ref in ((tm,ref_tm),(oms,ref_oms)):
            np.testing.assert_allclose(native,ref,rtol=2e-14,atol=0)
            errors.append(float(np.max(abs(native[mask_f]-ref[mask_f])/ref[mask_f])))
        driver_error = max(errors)
    rng = np.random.default_rng(20261230)
    psd = np.column_stack((tm[mask_f],oms[mask_f]))
    coeff = np.sqrt(FS*N*psd/4)*(rng.normal(size=psd.shape)+1j*rng.normal(size=psd.shape))
    driver = FourierEnsemble(f[mask_f],coeff)
    tm_samples = np.column_stack([driver.evaluate(j,t) for j in range(6)])
    oms_samples = np.column_stack([driver.evaluate(j+6,t) for j in range(6)])
    mid = t[len(t)//2]
    tau = np.array([model.at(link,np.array([mid]))[0][0] for link in LINKS])
    constant = TabulatedDelays(np.array([-100.,t[-1]+20]),np.tile(tau,(2,1)),np.zeros((2,6)))
    table = model.tabulate(np.arange(-100.,t[-1]+40.,20.))
    moving_rev = np.empty_like(tm_samples)
    frozen_rev = np.empty_like(tm_samples)
    laser_links = np.empty_like(tm_samples)
    laser = LaserEnsemble()
    raw_lasers = np.column_stack([laser.evaluate(j,t) for j in range(3)])
    for i,link in enumerate(LINKS):
        d,rate = model.at(link,t)
        moving_rev[:,i] = (1-rate)*driver.evaluate(REVERSE[i],t-d)
        frozen_rev[:,i] = driver.evaluate(REVERSE[i],t-tau[i])
        s,r = (int(k)-1 for k in link)
        laser_links[:,i] = (1-rate)*laser.evaluate(s,t-d)-raw_lasers[:,r]
    moving = combine_secondary_measurements(oms_samples,tm_samples,moving_rev)
    frozen = combine_secondary_measurements(oms_samples,tm_samples,frozen_rev)
    settings = dict(start_s=0.,cadence_s=1/FS,generation=2,
                    observable=Measurement.FRACTIONAL_FREQUENCY)
    y = michelson_xyz(moving,delays=table,**settings)
    z = michelson_xyz(frozen,delays=constant,**settings)
    laser_out = michelson_xyz(laser_links,delays=table,**settings)
    combined = michelson_xyz(laser_links+moving,delays=table,**settings)
    valid = (y.valid&z.valid&laser_out.valid&combined.valid).all(axis=1)
    w = static_michelson_transfer(f[mask_f],tau,generation=2)
    # Independent exact stationary frequency-domain realization.
    link_coeff = coeff[:,6:]+coeff[:,:6]+np.exp(-2j*np.pi*f[mask_f,None]*tau)*coeff[:,REVERSE]
    expected_coeff = np.einsum("fij,fj->fi",w,link_coeff)
    expected = FourierEnsemble(f[mask_f],expected_coeff)
    exact = np.column_stack([expected.evaluate(j,t[valid]) for j in range(3)])
    frozen_error = [rms(z.xyz[valid,j]-exact[:,j])/rms(exact[:,j]) for j in range(3)]
    motion = [rms(y.xyz[valid,j]-z.xyz[valid,j])/rms(z.xyz[valid,j]) for j in range(3)]
    closure = [rms(combined.xyz[valid,j]-laser_out.xyz[valid,j]-y.xyz[valid,j])/rms(y.xyz[valid,j])
               for j in range(3)]
    rotation = xyz_to_aet_matrix()
    aet = y.xyz[valid]@rotation.T
    laser_aet = laser_out.xyz[valid]@rotation.T
    p = periodogram(aet,SampleAxis(FS,len(aet)),("A","E","T"),
                    Observable.FRACTIONAL_FREQUENCY,window="boxcar")
    auto = np.diagonal(p.spectrum.values,axis1=1,axis2=2).real
    np.testing.assert_allclose(auto.sum(axis=0)*p.frequency_resolution_hz,
                               np.mean(aet*aet,axis=0),rtol=1e-12,atol=0)
    # Frozen theoretical spectral covariances at four orbital phases. These
    # are not the global PSD of a time-varying TDI process.
    probe_f = np.array([.003,.01,.03])
    probe_axis = FrequencyAxis(tuple(probe_f))
    cohs = []
    frozen_csd_errors = []
    for day in (0,91,182,273):
        tau_day = np.array([model.at(link,np.array([day*86400.]))[0][0] for link in LINKS])
        c = physical.static_link_spectrum(probe_axis,tau_day,backend=noise_backend,
                                          workers=noise_workers,**noise_args)
        if noise_backend == "rust":
            ref = physical.static_link_spectrum(probe_axis,tau_day,backend="python",**noise_args)
            scale = np.max(abs(ref.values),axis=(1,2))
            error = np.max(abs(c.values-ref.values),axis=(1,2))/scale
            assert np.max(error) <= 3e-14
            frozen_csd_errors.append(float(np.max(error)))
        a = rotation@static_michelson_transfer(probe_f,tau_day,generation=2)
        c_aet = a@c.values@a.conj().swapaxes(1,2)
        p_aet = np.diagonal(c_aet,axis1=1,axis2=2).real
        cohs.append(np.column_stack([abs(c_aet[:,i,j])/np.sqrt(p_aet[:,i]*p_aet[:,j])
                                     for i,j in ((0,1),(0,2),(1,2))]).tolist())
    record = {
        "source": "ESA CReMA 2.0 MIDA -20 deg, retarded heliocentric geometric delays",
        "source_sha256": list(HASHES),"epoch_tcb":EPOCH,"samples":N,"sample_rate_hz":FS,
        "noise_backend": noise_backend, "noise_workers": noise_workers,
        "driver_psd_max_relative_error_vs_python": driver_error,
        "frozen_csd_max_scaled_error_vs_python": max(frozen_csd_errors,default=None),
        "valid_samples":int(valid.sum()),"observable":"fractional_frequency","secondary_band_hz":list(BAND),
        "driver_levels_sender_receiver": {link: [level.acceleration_asd,level.displacement_asd]
                                           for link,level in zip(LINKS,physical.levels)},
        "frozen_time_domain_vs_exact_fourier_relative_rms": frozen_error,
        "moving_vs_midpoint_frozen_relative_rms": motion,
        "linear_combination_relative_rms_error": closure,
        "secondary_AET_rms": [rms(aet[:,i]) for i in range(3)],
        "laser_residual_AET_rms": [rms(laser_aet[:,i]) for i in range(3)],
        "frozen_coherency_probe_frequencies_hz": probe_f.tolist(),
        "frozen_coherency_magnitude_AE_AT_ET_by_epoch_days_0_91_182_273": cohs,
        "runtime_s":time.perf_counter()-started,
        "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    assert max(frozen_error)<1e-10
    assert max(closure)<1e-5
    assert all(0<a<.01 for a in motion)
    assert all(a<.01*b for a,b in zip(record["laser_residual_AET_rms"],record["secondary_AET_rms"]))
    return (record,t[valid],aet,laser_aet,p) if return_arrays else record


def compare_noise_backends(directory, workers=4):
    """Same primitive Gaussian draws and geometry; only the noise kernel changes."""
    native,t,aet,laser,p = run(directory,return_arrays=True,noise_backend="rust",noise_workers=workers)
    ref,t_ref,aet_ref,laser_ref,p_ref = run(directory,return_arrays=True,noise_backend="python")
    np.testing.assert_array_equal(t,t_ref)
    np.testing.assert_array_equal(laser,laser_ref)
    time_errors = [rms(aet[:,i]-aet_ref[:,i])/rms(aet_ref[:,i]) for i in range(3)]
    # Normalize each cross-spectrum by the geometric mean of the corresponding
    # auto spectral norms; a small or vanishing cross term is not a denominator.
    c, c_ref = p.spectrum.values, p_ref.spectrum.values
    csd_errors = []
    for i in range(3):
        for j in range(i,3):
            scale = np.sqrt(np.linalg.norm(c_ref[:,i,i])*np.linalg.norm(c_ref[:,j,j]))
            csd_errors.append(float(np.linalg.norm(c[:,i,j]-c_ref[:,i,j])/scale))
    assert max(time_errors) < 1e-11
    assert max(csd_errors) < 3e-11
    native["same_seed_reference_AET_relative_rms"] = time_errors
    native["same_seed_reference_CSD_max_scaled_l2"] = max(csd_errors)
    native["python_reference_runtime_s"] = ref["runtime_s"]
    return native


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    parser.add_argument("--noise-backend",choices=("rust","python"),default="rust")
    parser.add_argument("--noise-workers",type=int,default=1)
    parser.add_argument("--compare-noise-reference",action="store_true")
    args = parser.parse_args()
    if args.compare_noise_reference:
        if args.noise_backend != "rust":
            parser.error("comparison requires the Rust backend")
        result = compare_noise_backends(args.orbit_directory,args.noise_workers)
    else:
        result = run(args.orbit_directory,noise_backend=args.noise_backend,noise_workers=args.noise_workers)
    print(json.dumps(result,indent=2))
