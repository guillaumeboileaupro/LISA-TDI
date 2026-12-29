# SPDX-License-Identifier: GPL-3.0-only
"""Bounded moving-arm broadband and isotropic-covariance qualification."""
import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np

from lisa_tdi.broadband import SampledStrain, xyz_strain_response
from lisa_tdi.channel_basis import xyz_to_aet_matrix
from lisa_tdi.ephemeris import GeometricDelays, read_esa_oem
from lisa_tdi.plane_wave import PolarizationFrame, xyz_response
from lisa_tdi.sky_response import gauss_legendre_sky, isotropic_xyz_response
from moving_arm_laser_pilot import EPOCH, HASHES


def model_from_directory(directory):
    return GeometricDelays(tuple(read_esa_oem(
        directory/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j+1}.oem",
        epoch_tcb=EPOCH, expected_sha256=digest) for j,digest in enumerate(HASHES)))


def run(directory, native=False):
    start=time.perf_counter()
    model=model_from_directory(directory)
    epochs=86400.*np.array([0,91,182,273])
    frequencies=np.geomspace(.0001,.1,16)
    basis=xyz_to_aet_matrix()
    matrices=[]
    for n in (12,24,48):
        r=isotropic_xyz_response(epochs,frequencies,geometry=model,
                                  sky=gauss_legendre_sky(n,2*n),generation=2)
        matrices.append(basis@r@basis.T)
    native_metrics={}
    if native:
        from lisa_tdi.native_sky import isotropic_xyz_response_native
        durations=[]
        backend=[]
        for workers in (1,4):
            begun=time.perf_counter()
            native_response=isotropic_xyz_response_native(
                epochs,frequencies,geometry=model,sky=gauss_legendre_sky(24,48),
                generation=2,workers=workers)
            durations.append(time.perf_counter()-begun)
            backend.append(basis@native_response@basis.T)
        np.testing.assert_array_equal(backend[0],backend[1])
        scale=np.linalg.norm(matrices[1],axis=(-2,-1))
        err=float(np.max(np.linalg.norm(backend[0]-matrices[1],axis=(-2,-1))/scale))
        assert err<2e-10
        native_metrics=dict(native_workers=[1,4],native_runtime_s=durations,
                            native_matrix_error=err)
    ref=matrices[-1]
    normal=np.linalg.norm(ref,axis=(-2,-1))
    errors=[float(np.max(np.linalg.norm(r-ref,axis=(-2,-1))/normal)) for r in matrices[:-1]]
    autos=np.diagonal(ref,axis1=-2,axis2=-1).real
    auto_errors=[np.max(np.abs(np.diagonal(r,axis1=-2,axis2=-1).real-autos)/autos,
                        axis=(0,1)).tolist() for r in matrices[:-1]]
    assert errors[1]<2e-6
    assert max(auto_errors[1])<2e-5
    assert np.min(np.linalg.eigvalsh(ref)/normal[...,None])>-1e-12
    # Independent broadband reference: sum of analytic moving-arm responses.
    rng=np.random.default_rng(42)
    f=np.linspace(.002,.09,32)
    a=(rng.normal(size=(len(f),2))+1j*rng.normal(size=(len(f),2)))*1e-21
    k=np.array([1.,2.,3.])/np.sqrt(14)
    u=np.array([-2.,1.,0.])/np.sqrt(5)
    frame=PolarizationFrame(u,np.cross(k,u),k)
    t=np.arange(128.,384.,.5)
    expected=sum((xyz_response(t,x,geometry=model,frame=frame,generation=2)@h).real
                 for x,h in zip(f,a))
    broadband=[]
    for dt in (1.,.5,.25):
        q=np.arange(-800.,1100.+dt,dt)
        phase=np.exp(2j*np.pi*q[:,None]*f)
        s=SampledStrain((phase@a).real,start_s=q[0],cadence_s=dt,
                        derivatives=(phase@(2j*np.pi*f[:,None]*a)).real)
        y=xyz_strain_response(t,geometry=model,frame=frame,strain=s,generation=2)
        assert y.valid.all()
        broadband.append((np.linalg.norm(y.values-expected,axis=0)/
                          np.linalg.norm(expected,axis=0)).tolist())
    assert max(broadband[-1])<1e-5
    return dict(source_sha256=list(HASHES),epoch_tcb=EPOCH,epochs_days=(epochs/86400).tolist(),
                frequencies_hz=frequencies.tolist(),quadrature_mu=[12,24,48],
                quadrature_phi=[24,48,96],max_relative_matrix_error=errors,
                max_relative_auto_error_aet=auto_errors,
                aet_auto_response=autos.tolist(),broadband_modes=len(f),
                broadband_points=len(t),strain_cadence_s=[1.,.5,.25],
                broadband_relative_rms_xyz=broadband,
                **native_metrics, runtime_s=time.perf_counter()-start,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    parser.add_argument("--native",action="store_true")
    args=parser.parse_args()
    print(json.dumps(run(args.orbit_directory,args.native),indent=2))
