# SPDX-License-Identifier: GPL-3.0-only
"""Explicit Rust backend for sampled Michelson on tabulated directed delays."""
import numpy as np

from .michelson import Measurement, MichelsonResult
from .retarded import TabulatedDelays


def michelson_xyz_native(samples, *, start_s, cadence_s, delays, generation,
                         observable, degree=15, workers=1):
    """Match the reference contract; no fallback or arbitrary delay callbacks."""
    if not isinstance(delays, TabulatedDelays):
        raise ValueError("native sampled TDI requires TabulatedDelays")
    if (type(generation) is not int or generation not in (1, 2)
            or not isinstance(observable, Measurement)
            or type(degree) is not int or not 3 <= degree <= 31 or degree % 2 != 1
            or type(workers) is not int or not 1 <= workers <= 256):
        raise ValueError("invalid native TDI configuration")
    if np.iscomplexobj(samples):
        raise ValueError("real link measurements required")
    x = np.asarray(samples, dtype=float)
    if (x.ndim != 2 or x.shape[1] != 6 or not np.isfinite(x).all()
            or len(x) <= degree or not np.isfinite(start_s)
            or not np.isfinite(cadence_s) or cadence_s <= 0):
        raise ValueError("invalid sampled link measurements")
    # Keep input conversion outside the kernel; explicit native import failure.
    from lisa_tdi_native import sampled_michelson
    xyz, valid = sampled_michelson(
        x.tolist(), delays.times_s.tolist(), delays.light_times_s.tolist(),
        delays.light_time_rates.tolist(), float(start_s), float(cadence_s),
        generation, observable is Measurement.FRACTIONAL_FREQUENCY, degree, workers)
    return MichelsonResult(start_s + cadence_s*np.arange(len(x), dtype=float),
                           np.asarray(xyz), np.asarray(valid, dtype=bool),
                           observable, generation)
