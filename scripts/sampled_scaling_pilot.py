# SPDX-License-Identifier: GPL-3.0-only
"""Time, memory and bit identity of sampled eta and TDI-2 on long records (TDI-06.1).

Each measurement runs in its own process, so its peak memory is its own. The
same memory-mapped record is then shared between independent tasks, as a batch
system would do, and the assembled result is compared bit by bit. White noise
on moving synthetic arms: a resource test, not a physical simulation.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import platform
import tempfile
import time

import numpy as np
from lisa_tdi.intermediary import eta_links
from lisa_tdi.michelson import Measurement, michelson_xyz
from lisa_tdi.native_retarded import eta_links_native, michelson_xyz_native
from lisa_tdi.retarded import TabulatedDelays

CADENCE_S = .25
SIZES = (2**16,2**18,2**20)
SEED = 20270104


def delays(samples):
    """Arms breathing by up to 1e-8 s/s over a year, one node every 100 s."""
    t = np.arange(-200.,samples*CADENCE_S+101,100.)
    w = 2*np.pi/3.15e7
    phase = np.arange(6)
    return TabulatedDelays(t,8.3+.02*phase+.05*np.sin(w*t[:,None]+phase),.05*w*np.cos(w*t[:,None]+phase))


def peak_mib():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM"):
            return int(line.split()[1])/1024
    raise RuntimeError("process memory not available")


def task(job):
    """Process rows of the file; return resources, and write the result."""
    path,out,samples,step,backend,workers,rows = job
    # Memory-mapped pages that were read count as resident: read into memory
    # only what a task needs, and report the growth beyond it.
    x = np.memmap(path,dtype=float,mode="r",shape=(samples,18))
    cfg = dict(start_s=0.,cadence_s=CADENCE_S,delays=delays(samples))
    extra = {} if backend=="python" else dict(workers=workers,rows=rows)
    if step=="eta":
        data = [np.array(x[:,k:k+6]) for k in (0,6,12)] if rows is None else [x[:,k:k+6] for k in (0,6,12)]
        f = eta_links if backend=="python" else eta_links_native
        call = lambda: f(*data,**cfg,**extra)[0]
    else:
        data = np.array(x[:,:6]) if rows is None else x[:,:6]
        f = michelson_xyz if backend=="python" else michelson_xyz_native
        call = lambda: f(data,**cfg,generation=2,observable=Measurement.FRACTIONAL_FREQUENCY,**extra).xyz
    before = peak_mib()
    started = time.perf_counter()
    y = call()
    row = dict(step=step,backend=backend,samples=samples,workers=workers,wall_s=time.perf_counter()-started,
               extra_bytes_per_sample=(peak_mib()-before)*2**20/len(y),output_bytes_per_sample=8*y.shape[1])
    if out:
        first = 0 if rows is None else rows[0]
        target = np.memmap(out,dtype=float,mode="r+",shape=(samples,y.shape[1]))
        target[first:first+len(y)] = y
        target.flush()
    return row


def alone(job):
    with ProcessPoolExecutor(1,mp_context=multiprocessing.get_context("spawn")) as pool:
        return pool.submit(task,job).result()


def run(sizes,tasks):
    cores = os.cpu_count()
    out = dict(cpu=next((l.split(":")[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                         if l.startswith("model name")),platform.processor()),logical_cpus=cores,
               cadence_s=CADENCE_S,generation=2,degree=15,runs=[])
    with tempfile.TemporaryDirectory() as tmp:
        rng = np.random.default_rng(SEED)
        for samples in sizes:
            path = Path(tmp)/f"{samples}.f64"
            with open(path,"wb") as stream:
                for a in range(0,samples,65536):
                    rng.normal(size=(min(65536,samples-a),18)).tofile(stream)
            plans = [("native",w) for w in sorted({1,2,4,cores})]
            if samples==sizes[0]:
                plans.insert(0,("python",1))
            for step in ("eta","TDI-2"):
                out["runs"] += [alone((path,None,samples,step,b,w,None)) for b,w in plans]
        # Independent tasks on the largest record.
        width = 3
        files = [Path(tmp)/name for name in ("whole.f64","shared.f64")]
        for name in files:
            with open(name,"wb") as stream:
                stream.truncate(samples*width*8)
        alone((path,files[0],samples,"TDI-2","native",cores,None))
        edges = np.linspace(0,samples,tasks+1).astype(int).tolist()
        started = time.perf_counter()
        with ProcessPoolExecutor(tasks,mp_context=multiprocessing.get_context("spawn")) as pool:
            list(pool.map(task,[(path,files[1],samples,"TDI-2","native",1,(a,b)) for a,b in zip(edges,edges[1:])]))
        out["independent_tasks"] = dict(tasks=tasks,samples=samples,wall_s_with_start=time.perf_counter()-started,
            bit_identical=files[0].read_bytes()==files[1].read_bytes())
    return out


def check(out):
    assert out["independent_tasks"]["bit_identical"]
    largest = max(r["samples"] for r in out["runs"])
    for r in out["runs"]:
        if r["backend"]=="native" and r["samples"]==largest:
            # Output with validity and time, plus one block of fixed size.
            # Passing Python lists took about 650 bytes per sample.
            limit = r["output_bytes_per_sample"]+20+40*2**20/r["samples"]
            assert r["extra_bytes_per_sample"]<limit


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes",type=int,nargs="+",default=SIZES)
    parser.add_argument("--tasks",type=int,default=4)
    a = parser.parse_args()
    result = run(tuple(sorted(a.sizes)),a.tasks)
    print(json.dumps(result,indent=2))
    check(result)
