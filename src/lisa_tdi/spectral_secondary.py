# SPDX-License-Identifier: GPL-3.0-only
"""Direct finite observation covariance of independent OMS/TM spectral modes."""
from dataclasses import dataclass
import hashlib
import struct

import numpy as np

from gw_core.periodogram import Observable
from gw_core.time_varying_fourier import TimeVaryingFourierContract, TimeVaryingFourierObservation
from .compiled_response import SECONDARY_CHANNELS
from .retarded import TabulatedDelays


def _budget(value):
    if type(value) is not int or value < 0:
        raise ValueError("explicit nonnegative integer budget required")
    return value


def _identity(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("explicit model and assumption identities required")
    return value


@dataclass(frozen=True, eq=False)
class SpectralSecondaryModel:
    observation: TimeVaryingFourierContract
    model_id: str
    spectral_measure_id: str
    latent_channels: tuple[str, ...]
    frequency_count: int
    frequency_sha256: str
    weight_sha256: str
    response_sha256: str
    _covariance: bytes

    @property
    def covariance(self):
        n = self.observation.dimension
        return np.frombuffer(self._covariance, dtype="<f8").reshape(n, n)

    def nll(self, observed, *, max_working_bytes, max_terms):
        """Strict native Gaussian NLL; singular selections are rejected."""
        if not isinstance(observed, TimeVaryingFourierObservation) or observed.contract != self.observation:
            raise ValueError("incompatible observation geometry, calibration or time grid")
        budget = _budget(max_working_bytes)
        n = observed.coefficients.nbytes
        if n > budget:
            raise MemoryError("coefficient packing exceeds budget")
        from gw_rust_native import real_gaussian_nll
        return real_gaussian_nll(observed.coefficients.tobytes(), self._covariance,
                                 budget-n, _budget(max_terms))


def spectral_secondary_model(observation, delays, frequencies_hz, integrated_weights, *,
                             grid_zero_s, generation, model_id, spectral_measure_id,
                             max_working_bytes, max_terms):
    """Project a positive-frequency quadrature measure directly through TDI.

    integrated_weights[f, a] = S_a(f) df in fractional-frequency squared,
    not PSD densities, in SECONDARY_CHANNELS order (OMS then TM). Each node
    represents two independent real quadratures of that variance. Explicit
    positive strictly increasing nodes at or below Nyquist; no implicit
    aliasing, interpolation, endpoint folding, or generated periodic record.
    Model covariance is exact for this finite independent Gaussian measure.
    Continuous PSD quadrature accuracy must be checked separately.
    """
    if (not isinstance(observation, TimeVaryingFourierContract) or
        observation.observable is not Observable.FRACTIONAL_FREQUENCY or
        observation.channels not in (("X","Y","Z"),("A","E","T")) or
        not isinstance(delays, TabulatedDelays) or type(generation) is not int or generation not in (1,2)):
        raise ValueError("explicit fractional-frequency XYZ/AET observation and directed delays required")
    if (not isinstance(frequencies_hz,np.ndarray) or frequencies_hz.ndim != 1 or
        not frequencies_hz.size or frequencies_hz.dtype.kind not in "fiu" or
        not isinstance(integrated_weights,np.ndarray) or integrated_weights.dtype.kind not in "fiu" or
        integrated_weights.shape != (len(frequencies_hz),12)):
        raise ValueError("expected frequency vector and ordered twelve-driver numeric weights")
    budget = _budget(max_working_bytes)
    terms = _budget(max_terms)
    model_id = _identity(model_id)
    spectral_measure_id = _identity(spectral_measure_id)
    g = observation.geometry
    s = g.sampling
    cadence = 1./s.sample_axis.sample_rate_hz
    start = float(grid_zero_s+cadence*observation.first_sample_index)
    if not np.isfinite(start) or not np.isfinite(cadence) or cadence <= 0.:
        raise ValueError("invalid local reception grid")
    # Account for temporary conversion and native decoded numeric inputs;
    # caller-owned arrays and Python object/list overhead are not this budget.
    size = 8*13*len(frequencies_hz)
    if 2*size > budget:
        raise MemoryError("spectral input conversion exceeds numeric budget")
    f = np.ascontiguousarray(frequencies_hz,dtype="<f8")
    w = np.ascontiguousarray(integrated_weights,dtype="<f8")
    frequency_hash = hashlib.sha256(f.tobytes()).hexdigest()
    weight_hash = hashlib.sha256(w.tobytes()).hexdigest()
    digest = hashlib.sha256()
    for array in (delays.times_s,delays.light_times_s,delays.light_time_rates):
        digest.update(np.asarray(array,dtype="<f8",order="C").tobytes())
    digest.update(struct.pack("<ddQ",start,cadence,generation))
    digest.update("/".join(observation.channels).encode("ascii"))
    digest.update(b"direct-secondary-spectral-v1")
    from lisa_tdi_native import secondary_mode_covariance
    raw = secondary_mode_covariance(delays.times_s.tolist(),delays.light_times_s.tolist(),
        delays.light_time_rates.tolist(),start,cadence,generation,
        observation.channels==("A","E","T"),s.segment_samples,s.overlap_samples,s.segment_count,
        s.window,s.detrend_mean,list(g.bins),f.tolist(),w.tolist(),budget-size,terms)
    return SpectralSecondaryModel(observation,model_id,spectral_measure_id,SECONDARY_CHANNELS,
                                  len(f),frequency_hash,weight_hash,digest.hexdigest(),raw)
