# SPDX-License-Identifier: GPL-3.0-only
"""Bounded deterministic plane-wave and independent secondary-noise experiment."""
import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np

from gw_core.contracts import SampleAxis
from gw_core.periodogram import Observable, periodogram
from lisa_tdi.channel_basis import xyz_to_aet_matrix
from lisa_tdi.ephemeris import GeometricDelays, read_esa_oem
from lisa_tdi.michelson import Measurement, michelson_xyz
from lisa_tdi.plane_wave import PolarizationFrame, link_response, xyz_response
from moving_arm_laser_pilot import EPOCH, FS, HASHES, N
from moving_arm_secondary_pilot import run as secondary_run


def rms(x):
    return np.sqrt(np.mean(np.abs(x)**2, axis=0))


def run(directory):
    started = time.perf_counter()
    model = GeometricDelays(tuple(read_esa_oem(
        directory/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j+1}.oem",
        epoch_tcb=EPOCH, expected_sha256=digest) for j,digest in enumerate(HASHES)))
    t = np.arange(N)/FS
    table = model.tabulate(np.arange(-100., t[-1]+40., 20.))
    # Two independent deterministic plane waves; k points along propagation.
    k = np.array([1., 2., 3.])/np.sqrt(14)
    u = np.array([-2., 1., 0.])/np.sqrt(5)
    sources = (
        (.0037, PolarizationFrame(u, np.cross(k,u), k), np.array([2e-20, -1.2e-20j])),
        (.0243, PolarizationFrame([1.,0,0], [0,1.,0], [0,0,1.]), np.array([.5e-20j, 1e-20]))
    )
    links = sum((link_response(t,f,geometry=model,frame=frame) @ h).real
                for f,frame,h in sources)
    settings = dict(start_s=0., cadence_s=1/FS, generation=2,
                    observable=Measurement.FRACTIONAL_FREQUENCY)
    sampled = michelson_xyz(links, delays=table, **settings)
    valid = sampled.valid.all(axis=1)
    direct = sum((xyz_response(t[valid],f,geometry=model,frame=frame,generation=2) @ h).real
                 for f,frame,h in sources)
    relative = rms(sampled.xyz[valid]-direct)/rms(direct)
    assert np.max(relative)<1e-9
    # Noise pilot uses independent seeded TM/OMS drivers and laser realization.
    _, nt, secondary, laser, _ = secondary_run(directory, return_arrays=True)
    np.testing.assert_array_equal(t[valid], nt)
    signal = sampled.xyz[valid] @ xyz_to_aet_matrix().T
    noise = secondary+laser
    mixed = noise+signal
    ch = ("A","E","T")
    axis = SampleAxis(FS, len(signal))
    ps = [periodogram(x,axis,ch,Observable.FRACTIONAL_FREQUENCY,window="boxcar")
          for x in (signal,noise,mixed)]
    for x,p in zip((signal,noise,mixed),ps):
        auto = np.diagonal(p.spectrum.values,axis1=1,axis2=2).real
        np.testing.assert_allclose(auto.sum(axis=0)*p.frequency_resolution_hz,
                                   np.mean(x*x,axis=0),rtol=1e-12,atol=0)
    # Independent DFT calculation of the finite-realization cross terms.
    a,b = (np.fft.rfft(x,axis=0) for x in (signal,noise))
    cross = (a[:,:,None]*b[:,None,:].conj()+b[:,:,None]*a[:,None,:].conj())/(FS*len(signal))
    cross[1:-1 if len(signal)%2==0 else None] *= 2
    expected = ps[0].spectrum.values+ps[1].spectrum.values+cross
    closure = np.linalg.norm(ps[2].spectrum.values-expected)/np.linalg.norm(expected)
    assert closure<1e-12
    # Show orbital modulation without treating a moving response as a
    # stationary frequency-domain PSD or dividing by a null transfer.
    response = []
    for day in (0,91,182,273):
        probe = xyz_response(np.array([day*86400.]),sources[0][0],geometry=model,
                             frame=sources[0][1],generation=2)[0]
        aet = xyz_to_aet_matrix() @ probe
        response.append(np.sum(abs(aet)**2,axis=1).tolist())
    return {
        "source_sha256": list(HASHES), "epoch_tcb": EPOCH,
        "sample_rate_hz": FS, "sample_count": N, "valid_samples": int(valid.sum()),
        "harmonics_hz": [f for f,_,_ in sources],
        "polarization_frames_u_v_k": [[frame.u.tolist(),frame.v.tolist(),frame.k.tolist()]
                                     for _,frame,_ in sources],
        "complex_strain_amplitudes_re_im": [[[float(x.real),float(x.imag)] for x in h]
                                            for _,_,h in sources],
        "sampled_vs_direct_xyz_relative_rms": relative.tolist(),
        "signal_aet_rms": rms(signal).tolist(), "noise_aet_rms": rms(noise).tolist(),
        "complex_csd_mixed_closure_relative_frobenius": float(closure),
        "first_harmonic_aet_polarization_summed_response_power_by_epoch_days_0_91_182_273": response,
        "runtime_s": time.perf_counter()-started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory", type=Path)
    print(json.dumps(run(parser.parse_args().orbit_directory),indent=2))
