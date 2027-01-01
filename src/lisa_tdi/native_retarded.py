# SPDX-License-Identifier: GPL-3.0-only
"""Explicit Rust backend for sampled eta and Michelson on tabulated delays.

Work is done in blocks, so extra memory does not grow with the record. Results
are bit-identical for every block size, worker count and split into rows: long
records can be memory-mapped and shared between independent tasks.
"""
from math import ceil
from types import SimpleNamespace

import numpy as np

from .michelson import Measurement, MichelsonResult
from .retarded import TabulatedDelays

BLOCK_SAMPLES = 65536


def _count(value, upper=None):
    return type(value) is int and value >= 1 and (upper is None or value <= upper)


def _longest_delay(table):
    """Bound of the cubic Hermite light times over the whole table."""
    step = np.max(np.diff(table.times_s))
    return float(np.max(table.light_times_s)+8/27*step*np.max(abs(table.light_time_rates)))


def _blocks(kernel, fetch, total, width, *, delays, start_s, cadence_s, generation, observable,
            degree, workers, rows, block_samples, delay_count):
    """Call the kernel on consecutive rows, with the samples their delays need."""
    if not isinstance(delays, TabulatedDelays):
        raise ValueError("native sampled TDI requires TabulatedDelays")
    first,stop = (0,total) if rows is None else rows
    if (type(generation) is not int or generation not in (1, 2)
            or not isinstance(observable, Measurement)
            or type(degree) is not int or not 3 <= degree <= 31 or degree % 2 != 1
            or not _count(workers,256) or not _count(block_samples)
            or type(first) is not int or type(stop) is not int or not 0 <= first < stop <= total):
        raise ValueError("invalid native TDI configuration")
    if total <= degree or not np.isfinite(start_s) or not np.isfinite(cadence_s) or cadence_s <= 0:
        raise ValueError("invalid sampled measurements")
    past = ceil(delay_count*_longest_delay(delays)/cadence_s)+degree//2+2
    future = degree//2+2
    config = dict(times=delays.times_s.tolist(),delays=delays.light_times_s.tolist(),
                  rates=delays.light_time_rates.tolist(),start_s=float(start_s),cadence_s=float(cadence_s),
                  generation=generation,fractional_frequency=observable is Measurement.FRACTIONAL_FREQUENCY,
                  degree=degree,workers=workers,total=total)
    out = np.empty((stop-first,width))
    for a in range(first,stop,block_samples):
        b = min(a+block_samples,stop)
        low = max(a-past,0)
        slab = fetch(low,min(b+future,total))
        if not np.isfinite(slab).all():
            raise ValueError("invalid sampled measurements")
        kernel(slab,out[a-first:b-first],SimpleNamespace(origin=low,first=a,**config))
    return first,out


def michelson_xyz_native(samples, *, start_s, cadence_s, delays, generation,
                         observable, degree=15, workers=1, rows=None, block_samples=BLOCK_SAMPLES):
    """Match the reference contract; no fallback or arbitrary delay callbacks.

    rows=(first,stop) returns only these samples of the full result. Only the
    samples they need are read, so samples may be a numpy.memmap.
    """
    x = np.asarray(samples)
    if np.iscomplexobj(x):
        raise ValueError("real link measurements required")
    if x.ndim != 2 or x.shape[1] != 6:
        raise ValueError("invalid sampled link measurements")
    # Explicit native import failure.
    from lisa_tdi_native import sampled_michelson_block
    first,xyz = _blocks(sampled_michelson_block,lambda a,b: np.ascontiguousarray(x[a:b],dtype=float),
                        len(x),3,delays=delays,start_s=start_s,cadence_s=cadence_s,generation=generation,
                        observable=observable,degree=degree,workers=workers,rows=rows,
                        block_samples=block_samples,delay_count=4*generation-1)
    return MichelsonResult(start_s+cadence_s*np.arange(first,first+len(xyz),dtype=float),
                           xyz,~np.isnan(xyz),observable,generation)


def eta_links_native(sci, ref, tmi, *, start_s, cadence_s, delays, degree=15, workers=1,
                     rows=None, block_samples=BLOCK_SAMPLES):
    """Native form of intermediary.eta_links, with the rows of michelson_xyz_native."""
    parts = [np.asarray(x) for x in (sci,ref,tmi)]
    if any(np.iscomplexobj(x) or x.ndim != 2 or x.shape[1] != 6 or x.shape != parts[0].shape for x in parts):
        raise ValueError("invalid sampled carrier measurements")
    from lisa_tdi_native import sampled_eta_block
    _,eta = _blocks(sampled_eta_block,
                    lambda a,b: np.concatenate([x[a:b] for x in parts],axis=1,dtype=float),
                    len(parts[0]),6,delays=delays,start_s=start_s,cadence_s=cadence_s,generation=1,
                    observable=Measurement.FRACTIONAL_FREQUENCY,degree=degree,workers=workers,rows=rows,
                    block_samples=block_samples,delay_count=1)
    return eta,~np.isnan(eta)
