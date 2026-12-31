# SPDX-License-Identifier: GPL-3.0-only
"""TDI response to known signals of split-carrier primitives, such as glitches.

A covariance describes stationary noise; an isolated event needs its waveform.
Every retarded path of the covariance kernel is reused here, so a signal and
the noise of the same primitive follow the same equations.
"""
from collections.abc import Mapping

import numpy as np

from .channel_basis import xyz_to_aet_matrix
from .retarded import TabulatedDelays
from .spectral_secondary import _LOCKS, SidebandCalibration, SplitCarrierCalibration, _split_channels


def tdi_signal(signals,delays,calibration,*,start_s,cadence_s,count,generation=2,
        channels=("A","E","T"),max_paths):
    """(count, 3) fractional-frequency TDI samples of deterministic signals.

    signals maps a primitive name to a function of time, on the axis of the
    delay table, returning its fractional-frequency value. Functions are
    evaluated at exact retarded times, without interpolation. They must be
    defined back to the earliest one, about 70 s before start_s and earlier
    with locked lasers or a filter.

    calibration follows split_carrier_model with its drift, ranging, locking
    and filter. A locked laser copies its source, and a signal on its own
    primitive then means a disturbance the loop does not correct. An alias
    band has no meaning for a waveform and is refused.
    """
    if not isinstance(calibration,(SplitCarrierCalibration,SidebandCalibration)):
        raise ValueError("explicit split carrier or sideband calibration required")
    if not isinstance(delays,TabulatedDelays):
        raise ValueError("tabulated directed delays required")
    primitives = _split_channels(calibration)
    if not isinstance(signals,Mapping) or not signals or not set(signals) <= set(primitives) \
            or not all(callable(s) for s in signals.values()):
        raise ValueError("functions of known primitives required")
    if tuple(channels) not in (("X","Y","Z"),("A","E","T")):
        raise ValueError("expected XYZ or AET channels")
    if type(count) is not int or count <= 0 or type(max_paths) is not int or max_paths < 0:
        raise ValueError("positive sample count and nonnegative path budget required")
    filtering = calibration.filtering
    if filtering is not None and filtering.shift_hz:
        raise ValueError("a waveform has no alias band")
    import lisa_tdi_native
    drift,ranging,locking = getattr(calibration,"drift",None),calibration.ranging,calibration.locking
    raw = lisa_tdi_native.driver_paths(delays.times_s.tolist(),delays.light_times_s.tolist(),
        delays.light_time_rates.tolist(),start_s,cadence_s,generation,count,
        [primitives.index(name) for name in signals],list(calibration.clock_gains),
        list(calibration.optical_ratios),list(getattr(calibration,"modulation_ratios",())),max_paths,
        None if drift is None else (list(drift.clock_gain_rates),drift.reference_s,drift.tracked),
        None if ranging is None else (list(ranging.biases_s),list(ranging.rates),ranging.reference_s),
        None if locking is None else [_LOCKS[b] for b in locking.beams],filtering is not None)
    paths = np.frombuffer(raw,dtype="<f8").reshape(-1,6)
    sample,channel,driver = paths[:,:3].astype(int).T
    delay,weight,doppler = paths[:,3:].T
    epoch = start_s+cadence_s*sample-delay
    taps = ((1.,0.),) if filtering is None else tuple(zip(filtering.coefficients,filtering.lags_s))
    out = np.zeros(3*count)
    for k,signal in enumerate(signals.values()):
        mine = driver == k
        value = np.zeros(np.count_nonzero(mine))
        for tap,lag in taps:
            x = np.asarray(signal(epoch[mine]-lag*doppler[mine]))
            if x.shape != value.shape or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
                raise ValueError("signals must return one finite real value per time")
            value += tap*x
        out += np.bincount((3*sample+channel)[mine],weight[mine]*value,3*count)
    out = out.reshape(count,3)
    return out@xyz_to_aet_matrix().T if tuple(channels) == ("A","E","T") else out
