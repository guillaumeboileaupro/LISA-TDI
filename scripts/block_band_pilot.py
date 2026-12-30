# SPDX-License-Identifier: GPL-3.0-only
"""ESA CReMA qualification of the block-banded TDI-2 noise likelihood.

Per epoch, the banded likelihood of a short record is compared with the exact
dense one: expected difference and its standard deviation over data drawn from
the exact covariance. A longer record then measures scaling, against an
independent NumPy block Cholesky.

Levels are the illustrative ones of the split carrier pilot, NOT a mission
calibration. They are integrated down to 0 Hz, although the instrument is not
specified below 0.1 mHz: a sharp cutoff there correlates distant segments and
is kept as a control. The truncation error is specific to this sampling and
these bins. It grows with record length: dense records measure it exactly, and
a wider band measures it by sampling on the longest one.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable
import json
from pathlib import Path
import resource
import time

import numpy as np
from gw_core.contracts import SampleAxis
from gw_core.periodogram import Observable
from gw_core.spectral_provenance import EmpiricalSampling
from gw_core.stationary_fourier import FourierGeometry
from gw_core.time_varying_fourier import TimeVaryingFourierContract, TimeVaryingFourierObservation
from lisa_tdi.compiled_response import SECONDARY_CHANNELS
from lisa_tdi.native_broadband import NativeGeometry
from lisa_tdi.retarded import TabulatedDelays
from lisa_tdi.spectral_secondary import spectral_covariance_band, spectral_secondary_model, split_carrier_model
from finite_secondary_covariance_pilot import DAYS
from moving_arm_laser_pilot import EPOCH, HASHES
from near_null_pilot import secondary_weights

RATE,SAMPLES,OVERLAP = .5,256,128
SHORT,BANDWIDTH = 8,2
# Midpoint nodes per segment of a dense record: far correlations are tiny and
# need about seven nodes per inverse record duration. Banded tiles need fewer.
DENSITY,BAND_NODES = 512,1024
CUTOFF_HZ = 1e-4
WIDE,WIDE_NODES,DRAWS = 8,2048,200
BUDGET = dict(max_working_bytes=8_000_000_000,max_terms=50_000_000_000_000)


def observation(bins,segments):
    used = SAMPLES+(segments-1)*(SAMPLES-OVERLAP)
    sampling = EmpiricalSampling(SampleAxis(RATE,used),SAMPLES,OVERLAP,segments,0,"hann",True)
    return TimeVaryingFourierContract(FourierGeometry(sampling,bins),("A","E","T"),
        Observable.FRACTIONAL_FREQUENCY,("A-band","E-band","T-band"),
        f"ESA-CReMA-TCB-{EPOCH}",0,"zero-mean Gaussian secondary fixture")


@dataclass(frozen=True)
class Noise:
    """Primitive topology, its variances per node and carrier calibration."""
    channels: tuple
    weights: Callable
    calibration: object = None

    def measure(self,nodes,low=0.):
        df = (RATE/2-low)/nodes
        f = low+(np.arange(nodes)+.5)*df
        return f,self.weights(f,df)

    def dense(self,o,tab,f,w):
        if self.calibration is None:
            return spectral_secondary_model(o,tab,f,w,**options())
        return split_carrier_model(o,tab,f,w,calibration=self.calibration,primitive_channels=self.channels,**options())


REDUCED = Noise(SECONDARY_CHANNELS,secondary_weights)


def options():
    return dict(grid_zero_s=0.,generation=2,model_id="block band",
                spectral_measure_id="illustrative levels",**BUDGET)


def band(o,tab,nodes,bandwidth,workers,low=0.,noise=REDUCED):
    return spectral_covariance_band(o,tab,*noise.measure(nodes,low),primitive_channels=noise.channels,
        calibration=noise.calibration,bandwidth=bandwidth,workers=workers,**options())


def synthetic(o,coefficients):
    """Coefficients drawn directly, with no underlying sample record."""
    return TimeVaryingFourierObservation(o,"synthetic coefficients",coefficients.astype("<f8").tobytes())


def unpack(b):
    count = b.observation.geometry.sampling.segment_count
    return np.block([[b.block(i,j) for j in range(count)] for i in range(count)])


def dense_covariance(o,tab,nodes,workers,low,noise):
    """Exact dense covariance, summing independent groups of nodes."""
    f,w = noise.measure(nodes,low)
    groups = np.array_split(np.arange(nodes),4*workers)
    with ThreadPoolExecutor(workers) as pool:
        return sum(pool.map(lambda g:noise.dense(o,tab,f[g],w[g]).covariance,groups))


def truncation(tab,bins,segments,workers,widths,low=0.,noise=REDUCED):
    """Moments of NLL(band)-NLL(dense) for data drawn from the dense model."""
    c = dense_covariance(observation(bins,segments),tab,DENSITY*segments,workers,low,noise)
    sd = np.sqrt(np.diag(c))
    corr = c/sd[:,None]/sd
    chol = np.linalg.cholesky(corr)
    q = len(sd)//segments
    blocks = abs(corr).reshape(segments,q,segments,q).max(axis=(1,3))
    separation = abs(np.subtract.outer(np.arange(segments),np.arange(segments))).repeat(q,0).repeat(q,1)
    out = dict(segments=segments,correlation_condition=float(np.linalg.cond(corr)),
        max_correlation_by_separation=[float(max(np.diag(blocks,k))) for k in range(1,segments)],bandwidth={})
    for width in widths:
        r = np.where(separation<=width,corr,0.)
        entry = out["bandwidth"][width] = dict(smallest_eigenvalue=float(np.linalg.eigvalsh(r)[0]))
        if entry["smallest_eigenvalue"] > 1e-12:
            # Spectrum of the exact covariance whitened by the banded one.
            w = np.linalg.solve(np.linalg.cholesky(r),chol)
            x = np.linalg.eigvalsh(w@w.T-np.eye(len(sd)))
            entry["mean_nll_difference"] = float(.5*(x-np.log1p(x)).sum())
            entry["std_nll_difference"] = float(np.sqrt(.5*(x*x).sum()))
    return out


def native_band(tab,bins,workers,noise=REDUCED):
    """Native blocks and likelihood against the native dense model."""
    o = observation(bins,SHORT)
    dense = noise.dense(o,tab,*noise.measure(BAND_NODES))
    q = o.dimension//SHORT
    separation = abs(np.subtract.outer(np.arange(SHORT),np.arange(SHORT))).repeat(q,0).repeat(q,1)
    b = band(o,tab,BAND_NODES,BANDWIDTH,workers,noise=noise)
    np.testing.assert_array_equal(unpack(b),np.where(separation<=BANDWIDTH,dense.covariance,0.))
    sd = np.sqrt(np.diag(dense.covariance))
    chol = np.linalg.cholesky(dense.covariance/sd[:,None]/sd)
    data = synthetic(o,sd*(chol@np.random.default_rng(20261230).standard_normal(len(sd))))
    full = band(o,tab,BAND_NODES,SHORT-1,workers,noise=noise).factor(**BUDGET).nll(data)
    try:
        band(o,tab,BAND_NODES,1,workers,noise=noise).factor(**BUDGET)
        rejected = False
    except ValueError as error:
        rejected = "positive definite" in str(error)
    return dict(blocks_identical=True,full_band_nll_error=float(abs(full-dense.nll(data,**BUDGET))),
                bandwidth_one_rejected=rejected)


def reference_draw(b,white):
    """Coefficients L white and their exact NLL, by explicit NumPy recursion."""
    count,q,k = b.observation.geometry.sampling.segment_count,b.rows_per_segment,b.bandwidth
    white = white.reshape(count,q)
    out = np.zeros((count,q))
    rows = {}
    total = count*q*np.log(2*np.pi)+(white**2).sum()
    for s in range(count):
        row = {}
        for t in range(max(0,s-k),s+1):
            a = b.block(s,t)-sum((row[u]@rows.get(t,row)[u].T for u in range(max(0,s-k),t)),np.zeros((q,q)))
            if t<s:
                row[t] = np.linalg.solve(rows[t][t],a.T).T
            else:
                # Physical scales are tiny: equilibrate the pivot block.
                d = np.sqrt(np.diag(a))
                row[t] = d[:,None]*np.linalg.cholesky(a/d[:,None]/d)
        rows[s] = row
        rows.pop(s-k-1,None)
        out[s] = sum(row[u]@white[u] for u in row)
        total += 2*np.log(np.diag(row[s])).sum()
    return out.ravel(),.5*total


def long_record(tab,bins,segments,workers):
    o = observation(bins,segments)
    clock = time.perf_counter
    t0 = clock()
    b = band(o,tab,BAND_NODES,BANDWIDTH,workers)
    t1 = clock()
    factor = b.factor(**BUDGET)
    t2 = clock()
    sd = np.sqrt(b.rows[np.arange(o.dimension),BANDWIDTH*b.rows_per_segment+np.arange(o.dimension)%b.rows_per_segment])
    x,ref = reference_draw(b,np.random.default_rng(1).standard_normal(o.dimension))
    data = synthetic(o,x)
    t3 = clock()
    got = factor.nll(data)
    t4 = clock()
    truncated = {}
    for name,cut in (("integrated_to_zero",0.),("with_cutoff",CUTOFF_HZ)):
        wide = band(o,tab,WIDE_NODES,WIDE,workers,cut)
        reference = wide.factor(**BUDGET)
        mean,std = reference.nll_difference(wide.narrow(BANDWIDTH).factor(**BUDGET),draws=DRAWS,seed=1)
        truncated[name] = dict(mean_nll_difference=mean,std_nll_difference=std)
        if not cut:
            mean,std = reference.nll_difference(factor,draws=DRAWS,seed=1)
            truncated["band_nodes_included"] = dict(mean_nll_difference=mean,std_nll_difference=std)
    # Halve the nodes: only the span of a tile has to be resolved.
    coarse = band(o,tab,BAND_NODES//2,BANDWIDTH,workers).rows
    column = np.zeros_like(coarse)
    q = b.rows_per_segment
    for d in range(BANDWIDTH+1):
        shift = BANDWIDTH-d
        column[shift*q:,d*q:(d+1)*q] = sd.reshape(-1,q)[:segments-shift].repeat(q,axis=0)
    column[column==0] = 1.
    change = float(np.max(abs(coarse-b.rows)/sd[:,None]/column))
    return dict(segments=segments,coordinates=o.dimension,duration_s=o.geometry.used_samples/RATE,
        workers=workers,band_bytes=b.rows.nbytes,dense_bytes=8*o.dimension**2,
        covariance_s=t1-t0,factor_s=t2-t1,nll_s=t4-t3,
        nll_error=float(abs(got-ref)),wide_bandwidth=WIDE,
        truncation_against_wide_band=truncated,halved_nodes_change=change)


def run(directory,workers,days,lengths):
    started = time.perf_counter()
    paths = [directory/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j+1}.oem" for j in range(3)]
    native = NativeGeometry.from_esa_oem(paths,epoch_tcb=EPOCH,expected_sha256=HASHES)

    def table(day,duration):
        grid = np.arange(-200.,duration+200.,100.)
        raw = native.tabulate(day*86400.+grid)
        return TabulatedDelays(grid,raw.light_times_s,raw.light_time_rates)
    low = tuple(range(2,7))
    epochs = []
    for day in DAYS:
        tab = table(day,5000.)
        null = round(2/(4*float(tab.light_times_s[0].mean()))*SAMPLES/RATE)
        bins = dict(low=low,null=tuple(range(null-2,null+3)))
        epochs.append(dict(day=day,native=native_band(tab,low,workers),
            **{name:truncation(tab,b,SHORT,workers,(1,2,3,4)) for name,b in bins.items()}))
        if day==DAYS[0]:
            long = table(day,max(lengths)*(SAMPLES-OVERLAP)/RATE+2000.)
            growth = {name:[truncation(long,b,n,workers,(BANDWIDTH,WIDE),cut) for n in lengths]
                      for name,b,cut in (("low",low,0.),("null",bins["null"],0.),("low_with_cutoff",low,CUTOFF_HZ))}
    segments = int(days*86400*RATE)//(SAMPLES-OVERLAP)-1
    return dict(model="reduced OMS/TM, TDI-2 AET, ESA CReMA 2.0",
        limitations="illustrative levels extended to 0 Hz, sampled truncation on the longest record",
        sampling=dict(rate_hz=RATE,segment_samples=SAMPLES,overlap_samples=OVERLAP),
        short_segments=SHORT,nodes_per_dense_segment=DENSITY,band_nodes=BAND_NODES,
        epochs=epochs,growth=growth,
        long_record=long_record(table(0,days*86400.+1000.),low,segments,workers),
        elapsed_s=time.perf_counter()-started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def check(result):
    for e in result["epochs"]:
        assert e["native"]["bandwidth_one_rejected"] and e["native"]["full_band_nll_error"] < 1e-7
        for name in ("low","null"):
            assert "std_nll_difference" not in e[name]["bandwidth"][1]
            assert e[name]["bandwidth"][BANDWIDTH]["std_nll_difference"] < 1e-6
    for name,records in result["growth"].items():
        for r in records:
            std = r["bandwidth"][BANDWIDTH]["std_nll_difference"]
            assert std > 1e-5 if name=="low_with_cutoff" else std < 1e-5
    assert result["long_record"]["truncation_against_wide_band"]["band_nodes_included"]["std_nll_difference"] < 1e-2
    assert result["long_record"]["nll_error"] < 1e-5
    assert result["long_record"]["halved_nodes_change"] < 1e-6


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--record-days",type=float,default=1.)
    parser.add_argument("--growth-segments",type=int,nargs="+",default=[16],help="lengths of the longer dense records")
    args = parser.parse_args()
    result = run(args.orbit_directory,args.workers,args.record_days,args.growth_segments)
    print(json.dumps(result,indent=2,allow_nan=False))
    check(result)
