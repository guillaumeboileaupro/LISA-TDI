# SPDX-License-Identifier: GPL-3.0-only
"""Direct finite observation covariance of independent or correlated OMS/TM modes."""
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


@dataclass(frozen=True, eq=False)
class SpectralSecondaryBlock:
    """An exact finite covariance tile with the global observation identity.

    It is not a standalone likelihood: cross blocks must not be discarded.
    Ranges are (first segment, segment count), and coefficient order is
    the matching consecutive subset of the full observation's row labels.
    """
    observation: TimeVaryingFourierContract
    model_id: str
    spectral_measure_id: str
    latent_channels: tuple[str, ...]
    frequency_count: int
    frequency_sha256: str
    weight_sha256: str
    response_sha256: str
    left: tuple[int, int]
    right: tuple[int, int]
    _covariance: bytes

    @property
    def rows_per_segment(self):
        return self.observation.dimension//self.observation.geometry.sampling.segment_count

    def _slice(self, interval):
        first,count=interval
        return slice(first*self.rows_per_segment,(first+count)*self.rows_per_segment)

    @property
    def row_slice(self):
        return self._slice(self.left)

    @property
    def column_slice(self):
        return self._slice(self.right)

    @property
    def covariance(self):
        return np.frombuffer(self._covariance,dtype="<f8").reshape(
            self.left[1]*self.rows_per_segment,self.right[1]*self.rows_per_segment)

    def matches(self, other):
        """True only for blocks/models of the identical global spectral measure."""
        if not isinstance(other,(SpectralSecondaryBlock,SpectralSecondaryModel)):
            return False
        return all(getattr(self,name)==getattr(other,name) for name in (
            "observation","model_id","spectral_measure_id","latent_channels","frequency_count",
            "frequency_sha256","weight_sha256","response_sha256"))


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
    return _spectral_secondary(observation,delays,frequencies_hz,integrated_weights,
        grid_zero_s=grid_zero_s,generation=generation,model_id=model_id,
        spectral_measure_id=spectral_measure_id,max_working_bytes=max_working_bytes,
        max_terms=max_terms,block=None)


def spectral_secondary_covariance_block(observation,delays,frequencies_hz,integrated_weights,*,
        left,right,grid_zero_s,generation,model_id,spectral_measure_id,max_working_bytes,max_terms):
    """Exact covariance between two contiguous global segment ranges.

    Only their sample supports are evaluated, not the intervening segments.
    The same frequencies, weights, epoch, calibration and observation
    geometry must be used for every tile. No independence or sparsity
    approximation is imposed.
    """
    return _spectral_secondary(observation,delays,frequencies_hz,integrated_weights,
        grid_zero_s=grid_zero_s,generation=generation,model_id=model_id,
        spectral_measure_id=spectral_measure_id,max_working_bytes=max_working_bytes,
        max_terms=max_terms,block=_ranges(observation,left,right))


def _ranges(observation,left,right):
    if not isinstance(observation,TimeVaryingFourierContract):
        raise ValueError("explicit global observation required")
    total=observation.geometry.sampling.segment_count
    def interval(x):
        if (not isinstance(x,(tuple,list)) or len(x)!=2 or
            any(type(v) is not int for v in x) or x[0]<0 or x[1]<=0 or x[0]+x[1]>total):
            raise ValueError("segment range must be (first,count) within global observation")
        return tuple(x)
    return interval(left),interval(right)


def _primitive_order(channels):
    if not isinstance(channels,(tuple,list)) or tuple(channels)!=SECONDARY_CHANNELS:
        raise ValueError("factor rows must follow the explicit SECONDARY_CHANNELS ordering")


def spectral_secondary_factor_model(observation,delays,frequencies_hz,integrated_factors,*,
        primitive_channels,grid_zero_s,generation,model_id,spectral_measure_id,
        max_working_bytes,max_terms):
    """Project a caller-supplied complex primitive CSD factor through TDI.

    B has shape (positive frequency, 12 ordered primitives, independent
    mode count), with B B^H = S(f) df in fractional-frequency squared.
    S_ab = E[x_a x_b*] / Hz, for the +i 2 pi f t harmonic convention;
    independent real and imaginary quadratures each have unit variance.
    B contains sqrt-integrated-power amplitudes, not PSDs or a CSD matrix.
    Rectangular and rank-deficient factors are accepted without regularization.
    The caller owns the physical spectrum, factorization, units and band.
    This propagates the reduced OMS/TM measurement topology only.
    """
    _primitive_order(primitive_channels)
    return _spectral_secondary(observation,delays,frequencies_hz,integrated_factors,
        grid_zero_s=grid_zero_s,generation=generation,model_id=model_id,
        spectral_measure_id=spectral_measure_id,max_working_bytes=max_working_bytes,
        max_terms=max_terms,block=None,factor=True)


def spectral_secondary_factor_block(observation,delays,frequencies_hz,integrated_factors,*,
        primitive_channels,left,right,grid_zero_s,generation,model_id,spectral_measure_id,
        max_working_bytes,max_terms):
    """Exact rectangular block for the same global complex factor measure."""
    _primitive_order(primitive_channels)
    return _spectral_secondary(observation,delays,frequencies_hz,integrated_factors,
        grid_zero_s=grid_zero_s,generation=generation,model_id=model_id,
        spectral_measure_id=spectral_measure_id,max_working_bytes=max_working_bytes,
        max_terms=max_terms,block=_ranges(observation,left,right),factor=True)


def _spectral_secondary(observation,delays,frequencies_hz,integrated_weights,*,
        grid_zero_s,generation,model_id,spectral_measure_id,max_working_bytes,max_terms,block,factor=False):
    if (not isinstance(observation, TimeVaryingFourierContract) or
        observation.observable is not Observable.FRACTIONAL_FREQUENCY or
        observation.channels not in (("X","Y","Z"),("A","E","T")) or
        not isinstance(delays, TabulatedDelays) or type(generation) is not int or generation not in (1,2)):
        raise ValueError("explicit fractional-frequency XYZ/AET observation and directed delays required")
    if (not isinstance(frequencies_hz,np.ndarray) or frequencies_hz.ndim != 1 or
        not frequencies_hz.size or frequencies_hz.dtype.kind not in "fiu" or
        not isinstance(integrated_weights,np.ndarray)):
        raise ValueError("expected a real frequency vector and a numeric measure array")
    if factor:
        if (integrated_weights.dtype.kind not in "fciu" or integrated_weights.ndim!=3 or
            integrated_weights.shape[:2]!=(len(frequencies_hz),len(SECONDARY_CHANNELS)) or
            integrated_weights.shape[2]<=0):
            raise ValueError("expected (frequency, twelve primitives, positive mode count) complex factor")
    elif (integrated_weights.dtype.kind not in "fiu" or
          integrated_weights.shape!=(len(frequencies_hz),len(SECONDARY_CHANNELS))):
        raise ValueError("expected ordered twelve-driver real numeric weights")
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
    size = 8*len(frequencies_hz)+(16 if factor else 8)*integrated_weights.size
    if (3 if factor else 2)*size > budget:
        raise MemoryError("spectral input conversion exceeds numeric budget")
    f = np.ascontiguousarray(frequencies_hz,dtype="<f8")
    w = np.ascontiguousarray(integrated_weights,dtype="<c16" if factor else "<f8")
    frequency_hash = hashlib.sha256(f.tobytes()).hexdigest()
    if factor:
        # Keep the factor byte input for native decoding. Include the
        # representation and shape in the identity rather than pretending
        # equivalent CSD factorizations have identical input provenance.
        packed=w.tobytes()
        measure_digest=hashlib.sha256(b"direct-secondary-complex-factor-v1")
        measure_digest.update(struct.pack("<Q",w.shape[2]))
        measure_digest.update(packed)
        weight_hash=measure_digest.hexdigest()
    else:
        weight_hash = hashlib.sha256(w.tobytes()).hexdigest()
    digest = hashlib.sha256()
    for array in (delays.times_s,delays.light_times_s,delays.light_time_rates):
        digest.update(np.asarray(array,dtype="<f8",order="C").tobytes())
    digest.update(struct.pack("<ddQ",start,cadence,generation))
    digest.update("/".join(observation.channels).encode("ascii"))
    digest.update(b"direct-secondary-spectral-v1")
    args=(delays.times_s.tolist(),delays.light_times_s.tolist(),delays.light_time_rates.tolist(),
        start,cadence,generation,observation.channels==("A","E","T"),s.segment_samples,
        s.overlap_samples,s.segment_count,s.window,s.detrend_mean,list(g.bins),f.tolist())
    identity=(observation,model_id,spectral_measure_id,SECONDARY_CHANNELS,len(f),
              frequency_hash,weight_hash,digest.hexdigest())
    if factor:
        from lisa_tdi_native import secondary_factor_covariance
        raw=secondary_factor_covariance(*args,w.shape[2],packed,
            [] if block is None else list(block),budget-size,terms)
        if block is None:
            return SpectralSecondaryModel(*identity,raw)
        return SpectralSecondaryBlock(*identity,*block,raw)
    args=(*args,w.tolist())
    if block is None:
        from lisa_tdi_native import secondary_mode_covariance
        raw=secondary_mode_covariance(*args,budget-size,terms)
        return SpectralSecondaryModel(*identity,raw)
    from lisa_tdi_native import secondary_mode_covariance_block
    raw=secondary_mode_covariance_block(*args,*block,budget-size,terms)
    return SpectralSecondaryBlock(*identity,*block,raw)
