# SPDX-License-Identifier: GPL-3.0-only
"""Direct finite observation covariance of primitive noise modes.

Two measurement topologies share one native retarded kernel: the reduced
twelve OMS/TM drivers, and split SCI/REF/TMI carriers composed into eta.
"""
from dataclasses import dataclass, replace
import hashlib
import struct

import numpy as np

from gw_core.periodogram import Observable
from gw_core.time_varying_fourier import TimeVaryingFourierContract, TimeVaryingFourierObservation
from .compiled_response import SECONDARY_CHANNELS
from .retarded import TabulatedDelays


_MOSAS=("12","21","13","31","23","32")
# Receiver-first LISA-Noise primitives (MOSA ij sits on spacecraft i, facing
# j), unlike the sender-first SECONDARY_CHANNELS; checked against native labels.
SPLIT_CARRIER_CHANNELS=tuple(f"{family}_{m}" for family in (
    "laser","tm","backlink","oms_sci","oms_ref","oms_tmi") for m in _MOSAS)+("clock_1","clock_2","clock_3")
SPLIT_SIDEBAND_CHANNELS=SPLIT_CARRIER_CHANNELS+tuple(
    f"{family}_{m}" for family in ("modulation","oms_sci_sb","oms_ref_sb") for m in _MOSAS)


def _budget(value):
    if type(value) is not int or value < 0:
        raise ValueError("explicit nonnegative integer budget required")
    return value


def _identity(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("explicit model and assumption identities required")
    return value


@dataclass(frozen=True)
class RangingError:
    """Measured minus true delay: biases_s + rates (t - reference_s).

    Six directed links in the delay table's order 12,21,13,31,23,32, sender
    first (link 21 is received on MOSA 12). t is the reception time, on the
    delay table's axis. The table holds the true light times; every delay
    applied by the processing uses the measured ones. The error is a known
    deterministic function: random ranging noise is not modelled.
    """
    biases_s: tuple[float, ...]
    rates: tuple[float, ...] = (0.,)*6
    reference_s: float = 0.

    def __post_init__(self):
        _calibration(self,biases_s=6,rates=6)
        if not np.isfinite(self.reference_s):
            raise ValueError("finite ranging reference time required")
        object.__setattr__(self,"reference_s",float(self.reference_s))


# Laser topologies N1..N6 with laser 12 on the cavity, in MOSA order. Same
# names and content as LISA Instrument 2.3.0.
_TOPOLOGIES={
    "N1":("cavity","distant","adjacent","distant","adjacent","adjacent"),
    "N2":("cavity","distant","adjacent","distant","adjacent","distant"),
    "N3":("cavity","distant","adjacent","adjacent","adjacent","distant"),
    "N4":("cavity","distant","adjacent","distant","distant","adjacent"),
    "N5":("cavity","adjacent","adjacent","distant","distant","adjacent"),
    "N6":("cavity","distant","distant","adjacent","adjacent","distant"),
}
_LOCKS={"cavity":0,"distant":1,"adjacent":2}


@dataclass(frozen=True)
class LaserLocking:
    """Beam followed by each laser, in MOSA order 12,21,13,31,23,32.

    "cavity": free, keeps its own noise. "distant" or "adjacent": the loop
    cancels every fluctuation of the SCI or REF carrier beatnote, so the laser
    copies the source beam, plus readout, backlink and clock noise seen there.
    The clock enters through the beatnote gain of that SCI or REF row.
    The laser rows of locked MOSAs in the spectral measure then mean loop
    residuals, not free-running noise: zero them for perfect loops.
    """
    beams: tuple[str, ...]

    def __post_init__(self):
        beams=tuple(self.beams)
        if len(beams)!=6 or not set(beams)<=set(_LOCKS):
            raise ValueError("six lasers, each on cavity, distant or adjacent beam, required")
        for mosa in _MOSAS:
            for _ in range(6):
                beam=beams[_MOSAS.index(mosa)]
                if beam=="cavity":
                    break
                mosa=mosa[::-1] if beam=="distant" else _adjacent(mosa)
            else:
                raise ValueError("every laser must lead back to one on a cavity")
        object.__setattr__(self,"beams",beams)

    @classmethod
    def standard(cls,name):
        """Published topology and primary laser, for example "N1-12"."""
        topology,_,primary=name.partition("-")
        if topology not in _TOPOLOGIES or primary not in _MOSAS:
            raise ValueError("expected N1..N6 and a primary MOSA, such as N1-12")
        role={primary[0]:"1",primary[1]:"2",_adjacent(primary)[1]:"3"}
        beams=_TOPOLOGIES[topology]
        return cls(tuple(beams[_MOSAS.index(role[m[0]]+role[m[1]])] for m in _MOSAS))

    @property
    def locked(self):
        """MOSAs whose laser follows another beam."""
        return tuple(m for m,b in zip(_MOSAS,self.beams) if b!="cavity")


def _adjacent(mosa):
    return mosa[0]+next(s for s in "123" if s not in mosa)


@dataclass(frozen=True)
class OnboardFilter:
    """FIR filter applied to every carrier and sideband beatnote on board.

    y(t) = sum over k of coefficients[k] x(t - k interval_s + advance_s).
    advance_s is the group delay already removed from the time stamps: half
    the length, (n-1)/2 interval_s, centres a symmetric filter, and 0 leaves
    its delay in the data. The same filter acts on all beatnotes.

    Sampling at telemetry_hz folds noise from other bands. alias = k selects
    the band k telemetry_hz + f, seen at f after sampling: the measure must
    then hold the onboard noise at |k telemetry_hz + f|. Bands are independent,
    so their covariances add. alias = 0 is the band itself. Time zero of the
    delay table must lie on the telemetry grid, and TDI interpolation between
    telemetry samples is taken as ideal.
    """
    coefficients: tuple[float, ...]
    interval_s: float
    advance_s: float = 0.
    telemetry_hz: float | None = None
    alias: int = 0

    def __post_init__(self):
        h=np.asarray(self.coefficients)
        if h.ndim!=1 or not 1<=h.size<=65536 or h.dtype.kind not in "fiu" or not np.isfinite(h).all():
            raise ValueError("expected 1 to 65536 finite real filter coefficients")
        if not (np.isfinite(self.interval_s) and self.interval_s>0. and np.isfinite(self.advance_s)):
            raise ValueError("positive filter interval and finite advance required")
        rate=self.telemetry_hz
        if type(self.alias) is not int or (self.alias and rate is None) or (
                rate is not None and not (np.isfinite(rate) and rate>0.)):
            raise ValueError("integer alias and positive telemetry rate required")
        object.__setattr__(self,"coefficients",tuple(float(v) for v in h))
        object.__setattr__(self,"interval_s",float(self.interval_s))
        object.__setattr__(self,"advance_s",float(self.advance_s))

    @property
    def shift_hz(self):
        return float(self.alias*self.telemetry_hz) if self.alias else 0.

    @property
    def lags_s(self):
        return tuple(k*self.interval_s-self.advance_s for k in range(len(self.coefficients)))

    def gain(self,frequencies_hz):
        """Complex response to exp(2 pi i f t), f being the onboard frequency."""
        x=np.multiply.outer(np.asarray(frequencies_hz,dtype=float),self.lags_s)
        return np.exp(-2j*np.pi*x)@np.array(self.coefficients)


def _processing(self):
    if self.ranging is not None and not isinstance(self.ranging,RangingError):
        raise ValueError("expected an explicit RangingError")
    if self.locking is not None and not isinstance(self.locking,LaserLocking):
        raise ValueError("expected an explicit LaserLocking")
    if self.filtering is not None and not isinstance(self.filtering,OnboardFilter):
        raise ValueError("expected an explicit OnboardFilter")
    if self.filtering is not None and getattr(self,"drift",None) is not None:
        raise ValueError("onboard filtering of drifting beatnotes is not modelled")


@dataclass(frozen=True)
class SplitCarrierCalibration:
    """Constant signed carrier calibration in the LISA-Noise conventions.

    clock_gains: 18 values in SCI, REF, TMI blocks, each a beatnote offset
    divided by the nominal optical frequency and (1 + nominal clock rate).
    optical_ratios: six local mean carriers over the same nominal frequency.
    Both follow MOSA order 12,21,13,31,23,32 and are held fixed over the
    observation; drifting Doppler beatnotes need an explicit error bound.
    ranging optionally gives the processing imperfect delays, and locking
    ties lasers together; they run freely otherwise. filtering applies one
    onboard filter to all beatnotes.
    """
    clock_gains: tuple[float, ...]
    optical_ratios: tuple[float, ...]
    ranging: RangingError | None = None
    locking: LaserLocking | None = None
    filtering: OnboardFilter | None = None

    def __post_init__(self):
        _processing(self)
        _calibration(self,clock_gains=18,optical_ratios=6)
        if min(self.optical_ratios)<=0:
            raise ValueError("positive optical ratios required")


def _calibration(self,**sizes):
    for name,size in sizes.items():
        x=np.asarray(getattr(self,name))
        if x.shape!=(size,) or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
            raise ValueError(f"expected {size} finite real {name}")
        object.__setattr__(self,name,tuple(float(v) for v in x))


@dataclass(frozen=True)
class BeatnoteDrift:
    """Linear drift: gains(t) = clock_gains + clock_gain_rates (t - reference_s).

    clock_gain_rates: 30 rates in 1/s, ordered as the gains. reference_s is
    on the delay table's time axis. Gains act at retarded epochs. tracked
    selects a correction following the drifting beatnotes, as measured
    beatnotes allow; otherwise its weights keep their reference values.
    """
    clock_gain_rates: tuple[float, ...]
    reference_s: float
    tracked: bool

    def __post_init__(self):
        _calibration(self,clock_gain_rates=30)
        if type(self.tracked) is not bool or not np.isfinite(self.reference_s):
            raise ValueError("explicit finite reference time and tracking choice required")
        object.__setattr__(self,"reference_s",float(self.reference_s))


@dataclass(frozen=True)
class SidebandCalibration:
    """Carrier plus SCI/REF sideband calibration, enabling clock correction.

    clock_gains: 30 values in SCI, REF, TMI, SCI_SB, REF_SB blocks. Sideband
    beatnote offsets include the received modulation frequency difference.
    modulation_ratios: six modulation over nominal optical frequencies.
    MOSA order and all other conventions follow SplitCarrierCalibration.
    drift optionally makes the 30 gains linear in time. ranging, locking
    and filtering follow SplitCarrierCalibration; filtering excludes drift.
    """
    clock_gains: tuple[float, ...]
    optical_ratios: tuple[float, ...]
    modulation_ratios: tuple[float, ...]
    drift: BeatnoteDrift | None = None
    ranging: RangingError | None = None
    locking: LaserLocking | None = None
    filtering: OnboardFilter | None = None

    def __post_init__(self):
        _processing(self)
        if self.drift is not None and not isinstance(self.drift,BeatnoteDrift):
            raise ValueError("expected an explicit BeatnoteDrift")
        _calibration(self,clock_gains=30,optical_ratios=6,modulation_ratios=6)
        if min(self.optical_ratios+self.modulation_ratios)<=0:
            raise ValueError("positive optical and modulation ratios required")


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


@dataclass(frozen=True, eq=False)
class SpectralSecondaryBand:
    """Covariance blocks of segments at most `bandwidth` apart.

    Stored blocks are exact. Farther blocks are treated as zero by `factor`
    and `nll`: a declared approximation, exact only for bandwidth equal to
    segment_count-1. Its error must be checked for the chosen geometry,
    band and record length. Too narrow a band is usually not positive
    definite, and is rejected rather than repaired.

    Row i of segment s covers segments s-bandwidth..s; columns before the
    first segment are zero.
    """
    observation: TimeVaryingFourierContract
    model_id: str
    spectral_measure_id: str
    latent_channels: tuple[str, ...]
    frequency_count: int
    frequency_sha256: str
    weight_sha256: str
    response_sha256: str
    bandwidth: int
    _covariance: bytes

    @property
    def rows_per_segment(self):
        return self.observation.dimension//self.observation.geometry.sampling.segment_count

    @property
    def rows(self):
        return np.frombuffer(self._covariance,dtype="<f8").reshape(self.observation.dimension,-1)

    def block(self,left,right):
        """Covariance of two segments, zero beyond the bandwidth."""
        count=self.observation.geometry.sampling.segment_count
        if any(type(v) is not int or not 0<=v<count for v in (left,right)):
            raise ValueError("segment index outside the observation")
        q=self.rows_per_segment
        if left<right:
            return self.block(right,left).T
        k=self.bandwidth-(left-right)
        return np.zeros((q,q)) if k<0 else self.rows[left*q:(left+1)*q,k*q:(k+1)*q]

    def narrow(self,bandwidth):
        """The same exact blocks, keeping only a smaller bandwidth."""
        if type(bandwidth) is not int or not 0<=bandwidth<=self.bandwidth:
            raise ValueError("expected a bandwidth no larger than the stored one")
        skip=(self.bandwidth-bandwidth)*self.rows_per_segment
        return replace(self,bandwidth=bandwidth,_covariance=self.rows[:,skip:].tobytes())

    def factor(self, *, max_working_bytes, max_terms):
        """Strict Cholesky factor, reusable for any number of observations."""
        from lisa_tdi_native import band_cholesky
        return SpectralSecondaryBandFactor(self.observation,self.bandwidth,band_cholesky(
            self._covariance,self.observation.geometry.sampling.segment_count,
            self.rows_per_segment,self.bandwidth,_budget(max_working_bytes),_budget(max_terms)))


@dataclass(frozen=True, eq=False)
class SpectralSecondaryBandFactor:
    """Lower factor of a SpectralSecondaryBand, in the same row layout."""
    observation: TimeVaryingFourierContract
    bandwidth: int
    _factor: bytes

    def nll(self, observed):
        """Joint Gaussian NLL of all segments under the banded covariance."""
        if not isinstance(observed, TimeVaryingFourierObservation) or observed.contract != self.observation:
            raise ValueError("incompatible observation geometry, calibration or time grid")
        from lisa_tdi_native import band_gaussian_nll
        count=self.observation.geometry.sampling.segment_count
        return band_gaussian_nll(observed.coefficients.astype("<f8").tobytes(),self._factor,
                                 count,self.observation.dimension//count,self.bandwidth)

    def color(self, white):
        """Coefficients with this banded covariance from unit normal draws."""
        n=self.observation.dimension
        x=np.asarray(white,dtype=float)
        if x.shape!=(n,) or not np.isfinite(x).all():
            raise ValueError("expected one finite normal draw per coordinate")
        count=self.observation.geometry.sampling.segment_count
        q,b=n//count,self.bandwidth
        rows=np.frombuffer(self._factor,dtype="<f8").reshape(count,q,b+1,q)
        x=np.concatenate((np.zeros(b*q),x)).reshape(-1,q)
        return sum(np.einsum("sij,sj->si",rows[:,:,k],x[k:k+count]) for k in range(b+1)).ravel()

    def nll_difference(self, other, *, draws, seed):
        """Sampled mean and standard deviation of other.nll-self.nll.

        Data are drawn from this factor. With self a wider or finer model of
        the same observation, this measures the error of a narrower band or
        coarser quadrature at the actual record length, at linear cost. It
        cannot see correlations that both models omit.
        """
        if not isinstance(other,SpectralSecondaryBandFactor) or other.observation!=self.observation:
            raise ValueError("expected another factor of the same observation")
        if type(draws) is not int or draws<2:
            raise ValueError("at least two draws required")
        rng=np.random.default_rng(seed)
        values=[]
        for _ in range(draws):
            data=TimeVaryingFourierObservation(self.observation,"synthetic band draw",
                self.color(rng.standard_normal(self.observation.dimension)).astype("<f8").tobytes())
            values.append(other.nll(data)-self.nll(data))
        return float(np.mean(values)),float(np.std(values,ddof=1))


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


def _split_channels(calibration):
    return SPLIT_SIDEBAND_CHANNELS if isinstance(calibration,SidebandCalibration) else SPLIT_CARRIER_CHANNELS


def _split_options(calibration,primitive_channels):
    if not isinstance(calibration,(SplitCarrierCalibration,SidebandCalibration)):
        raise ValueError("explicit split carrier or sideband calibration required")
    if not isinstance(primitive_channels,(tuple,list)) or tuple(primitive_channels)!=_split_channels(calibration):
        raise ValueError("measure rows must follow the explicit primitive ordering of the calibration")
    return calibration


def split_carrier_model(observation,delays,frequencies_hz,integrated_measure,*,calibration,
        primitive_channels,grid_zero_s,generation,model_id,spectral_measure_id,
        max_working_bytes,max_terms):
    """Propagate split SCI/REF/TMI carrier primitives through eta and TDI.

    With D the differentiated delay of link ji received on MOSA ij,
    xi_ij = SCI_ij + (REF_ij-TMI_ij)/2 + D(REF_ji-TMI_ji)/2, and eta keeps
    only lasers 12, 23, 31. All 39 primitives share the same latent modes
    at every reception and emission epoch, including laser and clock noise.

    integrated_measure is either real (frequency, 39) independent one-sided
    variances S_a(f) df, or a complex (frequency, 39, mode) factor B with
    B B^H the integrated CSD, in LISA-Noise fractional-frequency units.
    With SplitCarrierCalibration, clock noise is propagated uncorrected.
    With SidebandCalibration, measures have the 57 SPLIT_SIDEBAND_CHANNELS
    and differential sideband measurements remove clock noise along every
    TDI path. Sideband readout and modulation noise enter through that
    correction. Its gains may drift linearly. Either calibration accepts a
    RangingError, a LaserLocking and an OnboardFilter.
    """
    return _spectral_secondary(observation,delays,frequencies_hz,integrated_measure,
        grid_zero_s=grid_zero_s,generation=generation,model_id=model_id,
        spectral_measure_id=spectral_measure_id,max_working_bytes=max_working_bytes,
        max_terms=max_terms,block=None,factor=np.ndim(integrated_measure)==3,
        calibration=_split_options(calibration,primitive_channels))


def split_carrier_block(observation,delays,frequencies_hz,integrated_measure,*,calibration,
        primitive_channels,left,right,grid_zero_s,generation,model_id,spectral_measure_id,
        max_working_bytes,max_terms):
    """Exact rectangular tile of the matching split_carrier_model."""
    return _spectral_secondary(observation,delays,frequencies_hz,integrated_measure,
        grid_zero_s=grid_zero_s,generation=generation,model_id=model_id,
        spectral_measure_id=spectral_measure_id,max_working_bytes=max_working_bytes,
        max_terms=max_terms,block=_ranges(observation,left,right),
        factor=np.ndim(integrated_measure)==3,
        calibration=_split_options(calibration,primitive_channels))


def spectral_covariance_band(observation,delays,frequencies_hz,integrated_measure,*,
        primitive_channels,bandwidth,workers,grid_zero_s,generation,model_id,spectral_measure_id,
        max_working_bytes,max_terms,calibration=None):
    """Covariance blocks within a segment bandwidth, computed tile by tile.

    Memory and work grow linearly with the number of segments. Without
    calibration, primitives are the reduced SECONDARY_CHANNELS; otherwise
    they follow split_carrier_model. The measure is real (frequency,
    primitive) variances or a complex (frequency, primitive, mode) factor.
    Results do not depend on workers. Frequency nodes only need to resolve
    the time span of bandwidth+1 segments, not that of the whole record.

    A spectrum that stops abruptly inside the measured range, for example at
    a low-frequency cutoff, correlates segments at any separation, and no
    bandwidth captures that. Integrate down to 0 Hz where TDI suppresses the
    noise smoothly, and check with SpectralSecondaryBandFactor.nll_difference.
    """
    if calibration is None:
        _primitive_order(primitive_channels)
    else:
        _split_options(calibration,primitive_channels)
    if not isinstance(observation,TimeVaryingFourierContract):
        raise ValueError("explicit global observation required")
    if type(bandwidth) is not int or not 0<=bandwidth<observation.geometry.sampling.segment_count:
        raise ValueError("bandwidth must be an integer below the segment count")
    if type(workers) is not int or not 1<=workers<=256:
        raise ValueError("explicit worker count in 1..256 required")
    return _spectral_secondary(observation,delays,frequencies_hz,integrated_measure,
        grid_zero_s=grid_zero_s,generation=generation,model_id=model_id,
        spectral_measure_id=spectral_measure_id,max_working_bytes=max_working_bytes,
        max_terms=max_terms,block=None,factor=np.ndim(integrated_measure)==3,
        calibration=calibration,band=(bandwidth,workers))


def _spectral_secondary(observation,delays,frequencies_hz,integrated_weights,*,
        grid_zero_s,generation,model_id,spectral_measure_id,max_working_bytes,max_terms,block,factor=False,calibration=None,band=None):
    channels=SECONDARY_CHANNELS if calibration is None else _split_channels(calibration)
    modulation=getattr(calibration,"modulation_ratios",())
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
            integrated_weights.shape[:2]!=(len(frequencies_hz),len(channels)) or
            integrated_weights.shape[2]<=0):
            raise ValueError("expected (frequency, ordered primitive, positive mode count) complex factor")
    elif (integrated_weights.dtype.kind not in "fiu" or
          integrated_weights.shape!=(len(frequencies_hz),len(channels))):
        raise ValueError("expected ordered (frequency, primitive) real numeric weights")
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
        measure_digest=hashlib.sha256(b"direct-secondary-complex-factor-v1" if calibration is None
                                      else b"split-carrier-complex-factor-v1")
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
    if calibration is None:
        digest.update(b"direct-secondary-spectral-v1")
    else:
        digest.update(b"split-sideband-clock-corrected-v1" if modulation else b"split-carrier-eta-spectral-v1")
        values=(*calibration.clock_gains,*calibration.optical_ratios,*modulation)
        digest.update(struct.pack(f"<{len(values)}d",*values))
        drift=getattr(calibration,"drift",None)
        if drift is not None:
            digest.update(b"linear-beatnote-drift-v1")
            digest.update(struct.pack("<31d?",*drift.clock_gain_rates,drift.reference_s,drift.tracked))
        if calibration.ranging is not None:
            r=calibration.ranging
            digest.update(b"linear-ranging-error-v1")
            digest.update(struct.pack("<13d",*r.biases_s,*r.rates,r.reference_s))
        if calibration.locking is not None:
            digest.update(b"perfect-laser-locking-v1"+"/".join(calibration.locking.beams).encode("ascii"))
        if calibration.filtering is not None:
            h=calibration.filtering
            digest.update(b"onboard-fir-filter-v1")
            digest.update(struct.pack(f"<Q{len(h.coefficients)+2}d",len(h.coefficients),*h.coefficients,h.interval_s,h.advance_s))
            if h.shift_hz:
                digest.update(b"telemetry-alias-v1"+struct.pack("<d",h.shift_hz))
    args=(delays.times_s.tolist(),delays.light_times_s.tolist(),delays.light_time_rates.tolist(),
        start,cadence,generation,observation.channels==("A","E","T"),s.segment_samples,
        s.overlap_samples,s.segment_count,s.window,s.detrend_mean,list(g.bins),f.tolist())
    ranging=getattr(calibration,"ranging",None)
    if ranging is not None:
        ranging=(list(ranging.biases_s),list(ranging.rates),ranging.reference_s)
    locking=getattr(calibration,"locking",None)
    if locking is not None:
        locking=[_LOCKS[b] for b in locking.beams]
    filtering=getattr(calibration,"filtering",None)
    if filtering is not None:
        filtering=(list(filtering.coefficients),list(filtering.lags_s),filtering.shift_hz)
    identity=(observation,model_id,spectral_measure_id,channels,len(f),
              frequency_hash,weight_hash,digest.hexdigest())
    if band is not None:
        from lisa_tdi_native import covariance_band
        drift=getattr(calibration,"drift",None)
        raw=covariance_band(*args,w.shape[2] if factor else 0,packed if factor else w.tobytes(),
            list(getattr(calibration,"clock_gains",())),list(getattr(calibration,"optical_ratios",())),
            list(modulation),*band,budget-size,terms,
            None if drift is None else (list(drift.clock_gain_rates),drift.reference_s,drift.tracked),ranging,locking,filtering)
        return SpectralSecondaryBand(*identity,band[0],raw)
    if calibration is not None:
        import lisa_tdi_native
        native=lisa_tdi_native.SPLIT_SIDEBAND_PRIMITIVES if modulation else lisa_tdi_native.SPLIT_CARRIER_PRIMITIVES
        if tuple(native)!=channels:
            raise RuntimeError("native split carrier primitive identity mismatch")
        raw=lisa_tdi_native.split_carrier_covariance(*args,w.shape[2] if factor else 0,
            packed if factor else w.tobytes(),list(calibration.clock_gains),
            list(calibration.optical_ratios),list(modulation),
            [] if block is None else list(block),budget-size,terms,
            None if drift is None else (list(drift.clock_gain_rates),drift.reference_s,drift.tracked),ranging,locking,filtering)
        if block is None:
            return SpectralSecondaryModel(*identity,raw)
        return SpectralSecondaryBlock(*identity,*block,raw)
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
