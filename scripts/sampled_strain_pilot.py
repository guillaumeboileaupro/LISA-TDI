# SPDX-License-Identifier: GPL-3.0-only
"""Time, memory and precision of the sampled strain response (TDI-06.6).

Each timing runs in its own process on a memory-mapped white-noise strain. The
native response to harmonic waves is then compared with the Python reference in
A, E and T, at low frequency and at the first TDI zeros.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from lisa_tdi.broadband import SampledStrain, xyz_strain_response
from lisa_tdi.channel_basis import xyz_to_aet_matrix
from lisa_tdi.native_broadband import NativeStrain, xyz_strain_response_native
from lisa_tdi.plane_wave import PolarizationFrame
from dense_grid_pilot import T, geometry
from directional_response_pilot import model_from_directory
from sampled_scaling_pilot import peak_mib

CADENCE_S = .25
# Strain samples before and after the response: the heliocentric travel time.
PAD = 4000
SIZES = (2**18,2**20)
REFERENCE_SAMPLES = 2**14
K = np.array([.36,.48,.8])


def frame():
    u = np.cross(K,[0,0,1.])
    u /= np.linalg.norm(u)
    return PolarizationFrame(u,np.cross(K,u),K)


def times(samples):
    return T+CADENCE_S*np.arange(samples)


def respond(directory,backend,samples,strain,workers=1):
    native = backend=="native"
    g = geometry(directory) if native else model_from_directory(Path(directory))
    h = (NativeStrain if native else SampledStrain)(strain,start_s=T-PAD*CADENCE_S,cadence_s=CADENCE_S)
    config = dict(geometry=g,frame=frame(),strain=h,generation=2)
    return lambda t: (xyz_strain_response_native(t,workers=workers,**config) if native
                      else xyz_strain_response(t,**config))


def task(job):
    directory,path,backend,samples,workers = job
    strain = np.memmap(path,dtype=float,mode="r",shape=(samples+2*PAD,2))
    t = times(samples)
    # One short call first: imports and the orbit table are not counted.
    respond(directory,backend,samples,strain,workers)(t[:16])
    before = peak_mib()
    started = time.perf_counter()
    y = respond(directory,backend,samples,strain,workers)(t)
    assert y.valid.all()
    return dict(backend=backend,samples=samples,workers=workers,wall_s=time.perf_counter()-started,
                extra_bytes_per_sample=(peak_mib()-before)*2**20/samples)


def alone(job):
    with ProcessPoolExecutor(1,mp_context=multiprocessing.get_context("spawn")) as pool:
        return pool.submit(task,job).result()


def precision(directory):
    g = geometry(directory)
    arm = float(np.mean([g.at(link,np.array([T]))[0][0] for link in ("12","23","31")]))
    samples,m,rows = 4096,xyz_to_aet_matrix(),[]
    for zero,f in [(False,1e-4),(False,1e-3)]+[(True,n/(4*arm)) for n in (1,2,3)]:
        x = 2*np.pi*f*CADENCE_S*np.arange(-PAD,samples+PAD)
        strain = np.stack([np.cos(x),np.sin(x)],axis=1)
        a,b = (respond(directory,k,samples,strain)(times(samples)).values@m.T for k in ("native","python"))
        rms = np.sqrt(np.mean(b*b,axis=0))
        rows.append(dict(frequency_hz=f,tdi_zero=zero,rms=dict(zip("AET",rms.tolist())),
                         largest_error_over_rms=dict(zip("AET",(abs(a-b).max(axis=0)/rms).tolist()))))
    return rows


def run(directory,sizes):
    cores = os.cpu_count()
    out = dict(logical_cpus=cores,epoch_days=T/86400,cadence_s=CADENCE_S,generation=2,
               precision=precision(directory),runs=[])
    with tempfile.TemporaryDirectory() as tmp:
        for samples in (REFERENCE_SAMPLES,*sizes):
            path = Path(tmp)/f"{samples}.f64"
            np.random.default_rng(66).normal(size=(samples+2*PAD,2)).tofile(path)
            plans = ([("python",1),("native",1)] if samples==REFERENCE_SAMPLES
                     else [("native",w) for w in sorted({1,4,cores})])
            out["runs"] += [alone((directory,path,b,samples,w)) for b,w in plans]
    return out


def check(out):
    for row in out["precision"]:
        assert max(row["largest_error_over_rms"].values())<2e-5,row
    for row in out["runs"]:
        if row["backend"]=="native":
            # Result, validity and mapped input, plus blocks of fixed size.
            # Passing Python lists took about 500 bytes per sample.
            assert row["extra_bytes_per_sample"]<24+3+16+8+48*2**20/row["samples"],row


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--sizes",type=int,nargs="+",default=SIZES)
    a = parser.parse_args()
    result = run(a.directory,tuple(a.sizes))
    print(json.dumps(result,indent=2))
    check(result)
