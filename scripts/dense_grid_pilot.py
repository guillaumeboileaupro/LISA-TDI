# SPDX-License-Identifier: GPL-3.0-only
"""Time, memory and precision of the sky and spectral kernels (TDI-06.3).

Each timing runs in its own process, so its peak memory is its own. The
isotropic response is then compared, channel by channel and at the first TDI
zeros, with a direct 80-bit sum over the same paths and directions. This checks
the arithmetic only, not the paths or the angular resolution.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np
from gw_constants import C_M_S
from lisa_tdi.channel_basis import xyz_to_aet_matrix
from lisa_tdi.native_broadband import NativeGeometry
from lisa_tdi.native_sky import _terms, isotropic_xyz_response_native, sky_map_response_native
from lisa_tdi.spectral_secondary import spectral_covariance_band
from lisa_tdi.retarded import TabulatedDelays
from lisa_tdi.sky_map import HealpixMap
from lisa_tdi.sky_response import gauss_legendre_sky
from block_band_pilot import BUDGET, observation, secondary_weights, SECONDARY_CHANNELS
from moving_arm_laser_pilot import EPOCH, HASHES
from sampled_scaling_pilot import peak_mib
from split_carrier_pilot import CALIBRATION, P, quadrature

T = 30*86400.
FREQUENCIES = 1000
SKIES = ((6,12),(24,48))
MAPS = ((8,1),(16,1),(16,8))
SPECTRAL = ((12,24,256),(39,24,256),(39,24,512),(39,48,256))


def geometry(directory):
    paths = [Path(directory)/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j}.oem" for j in (1,2,3)]
    return NativeGeometry.from_esa_oem(paths,epoch_tcb=EPOCH,expected_sha256=HASHES)


def task(job):
    directory,kind,size,workers = job
    g = geometry(directory)
    f = np.linspace(1e-4,.1,FREQUENCIES)
    if kind=="isotropic":
        sky = gauss_legendre_sky(*size)
        call = lambda: isotropic_xyz_response_native([T],f,geometry=g,sky=sky,generation=2,workers=workers)
    elif kind=="map":
        nside,count = size
        rng = np.random.default_rng(6)
        maps = [HealpixMap(rng.uniform(size=12*nside**2),"RING","equatorial") for _ in range(count)]
        call = lambda: sky_map_response_native([T],f,maps,geometry=g,generation=2,workers=workers)
    else:
        primitives,segments,nodes = size
        grid = np.arange(-100.,(segments*128+300)*2.,10.)
        r = g.tabulate(T+grid)
        table = TabulatedDelays(grid,r.light_times_s,r.light_time_rates)
        df = .25/nodes
        x = (np.arange(nodes)+.5)*df
        if primitives==12:
            channels,weights,extra = SECONDARY_CHANNELS,secondary_weights(x,df),{}
        else:
            channels,weights,extra = P,quadrature(nodes,(0.,.25))[1],dict(calibration=CALIBRATION)
        o = observation(tuple(range(5,15)),segments)
        call = lambda: spectral_covariance_band(o,table,x,weights,bandwidth=2,workers=workers,
            primitive_channels=channels,grid_zero_s=0.,generation=2,model_id="dense-grid",
            spectral_measure_id="dense-grid",**BUDGET,**extra)
    before = peak_mib()
    started = time.perf_counter()
    call()
    return dict(kind=kind,size=list(size),workers=workers,wall_s=time.perf_counter()-started,
                extra_peak_mib=peak_mib()-before)


def alone(job):
    with ProcessPoolExecutor(1,mp_context=multiprocessing.get_context("spawn")) as pool:
        return pool.submit(task,job).result()


def extended_covariance(f,terms,sky):
    """AET covariance summed in 80-bit arithmetic over the given paths."""
    ld = np.longdouble
    pi = ld("3.14159265358979323846264338327950288")
    nu = f.astype(ld)[:,None]
    k,u,v = (x.astype(ld) for x in (sky.k,sky.u,sky.v))
    response = np.zeros((len(f),len(k),3,2),np.clongdouble)
    for channel,jacobian,offset,tau,position,direction in terms:
        d,r = np.array(direction,ld),np.array(position,ld)
        a,b = u@d,v@d
        # 1-k.n without cancellation.
        delta = ld(tau)*np.sum((d-k)**2,axis=1)/2
        x = pi*nu*delta
        phase = 2*pi*nu*(ld(offset)+k@r/ld(C_M_S)+delta/2)
        sinc = np.where(x==0,ld(1),np.sin(x)/np.where(x==0,ld(1),x))
        amplitude = -1j*pi*nu*ld(jacobian)*ld(tau)*sinc*(np.cos(phase)-1j*np.sin(phase))
        response[:,:,channel] += amplitude[:,:,None]*np.stack([a*a-b*b,2*a*b],axis=1)
    s = lambda n: np.sqrt(ld(n))
    basis = np.array([[2/s(6),-1/s(6),-1/s(6)],[0,-1/s(2),1/s(2)],[1/s(3)]*3])
    y = np.einsum("ac,fkcp->fkap",basis,response)
    return np.einsum("fkap,fkbp,k->fab",y,y.conj(),sky.weights.astype(ld))/(8*pi)


def precision(directory):
    g = geometry(directory)
    sky = gauss_legendre_sky(6,12)
    arm = float(np.mean([g.at(link,np.array([T]))[0][0] for link in ("12","23","31")]))
    zeros = np.arange(1,5)/(4*arm)
    f = np.concatenate(([1e-5,1e-4,1e-3,1e-2],zeros))
    expected = extended_covariance(f,_terms(T,g,2),sky)
    m = xyz_to_aet_matrix()
    actual = m@isotropic_xyz_response_native([T],f,geometry=g,sky=sky,generation=2)[0]@m.T
    return [dict(frequency_hz=float(x),tdi_zero=i>=4,
                 t_over_a=float((expected[i,2,2]/expected[i,0,0]).real),
                 relative_error={c:float(abs(actual[i,j,j]-expected[i,j,j])/expected[i,j,j].real)
                                 for j,c in enumerate("AET")}) for i,x in enumerate(f)]


def run(directory,quick):
    workers = sorted({1,4}|(set() if quick else {os.cpu_count()}))
    cpu = next((l.split(":")[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                if l.startswith("model name")),"unknown")
    cases = [("isotropic",s) for s in (SKIES[:1] if quick else SKIES)]
    cases += [("map",s) for s in (MAPS[:1] if quick else MAPS)]
    cases += [("spectral",s) for s in (SPECTRAL[:1] if quick else SPECTRAL)]
    return dict(cpu=cpu,logical_cpus=os.cpu_count(),epoch_days=T/86400,sky_frequencies=FREQUENCIES,
                sizes=dict(isotropic="latitudes, longitudes",map="nside, maps",
                           spectral="primitives, segments of 256 samples, frequency nodes"),
                precision=precision(directory),
                runs=[alone((directory,k,s,w)) for k,s in cases for w in workers])


def check(out):
    for row in out["precision"]:
        limit = 1e-9 if row["frequency_hz"]>=9e-5 else 1e-6
        assert max(row["relative_error"].values())<limit,row
    for row in out["runs"]:
        assert row["extra_peak_mib"]<1024,row


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--quick",action="store_true",help="smallest size of each kernel")
    a = parser.parse_args()
    result = run(a.directory,a.quick)
    print(json.dumps(result,indent=2))
    check(result)
