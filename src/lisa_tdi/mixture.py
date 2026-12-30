# SPDX-License-Identifier: GPL-3.0-only
"""Independent signal and noise components on one observation contract.

Every component keeps its own latent draws, seed stream and manifest. The
mixture is their sample-by-sample sum, never a draw from a summed detector
covariance. Reduced twelve-driver OMS/TM secondary noise only: no laser,
clock, bench or ranging noise.
"""
from dataclasses import dataclass, field
import hashlib
import json

import numpy as np

from gw_core.contracts import FrequencyAxis, SampleAxis
from gw_core.stochastic import IndependentSpectrumSampler
from gw_core.time_varying_fourier import TimeVaryingFourierContract
from .compiled_response import SECONDARY_CHANNELS
from .michelson import michelson_paths, path_links
from .optical_links import LINKS
from .retarded import retarded_chain

# Third spawn-key word: separates noise streams from the two-word
# (realization, node) keys of the sky, even for an equal root seed.
_NOISE_DOMAIN = 0x5EC0DA21


def _digest(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f8").tobytes()).hexdigest()


@dataclass(frozen=True, eq=False)
class SecondaryNoiseDraws:
    """Independent periodic OMS/TM drivers on a finite latent rFFT grid.

    driver_psd[f, a] is one-sided fractional-frequency PSD per Hz, in
    SECONDARY_CHANNELS order. DC and even-N Nyquist must be zero.
    """
    sample_axis: SampleAxis
    start_s: float
    driver_psd: np.ndarray
    root_seed: int
    frequencies_hz: np.ndarray = field(init=False)
    _sampler: IndependentSpectrumSampler = field(init=False, repr=False)

    def __post_init__(self):
        if (not isinstance(self.sample_axis, SampleAxis) or self.sample_axis.sample_count < 3
                or type(self.root_seed) is not int or self.root_seed < 0
                or np.ndim(self.start_s) != 0 or not np.isfinite(self.start_s)):
            raise ValueError("invalid latent noise grid or seed")
        n, fs = self.sample_axis.sample_count, self.sample_axis.sample_rate_hz
        f = np.fft.rfftfreq(n, 1/fs)
        sampler = IndependentSpectrumSampler(FrequencyAxis(tuple(f)), SECONDARY_CHANNELS,
                                             "fractional_frequency", self.driver_psd, self.sample_axis)
        psd = sampler.psd
        if psd[0].any() or (n % 2 == 0 and psd[-1].any()) or not psd.any():
            raise ValueError("driver PSD needs a nonempty interior band; DC/Nyquist must be zero")
        f.setflags(write=False)
        object.__setattr__(self, "start_s", float(self.start_s))
        object.__setattr__(self, "driver_psd", psd)
        object.__setattr__(self, "frequencies_hz", f)
        object.__setattr__(self, "_sampler", sampler)

    @property
    def active(self):
        return np.flatnonzero(self.driver_psd.any(axis=1))

    @property
    def integrated_weights(self):
        """S_a(f) df on the active bins: the exact finite measure drawn here."""
        return self.driver_psd[self.active]*self.sample_axis.sample_rate_hz/self.sample_axis.sample_count

    def draw_fourier(self, realization_id):
        """Unnormalized rFFT coefficients (frequency, driver)."""
        if type(realization_id) is not int or not 0 <= realization_id < 2**32:
            raise ValueError("invalid realization identity")
        seed = np.random.SeedSequence(self.root_seed, spawn_key=(realization_id, 0, _NOISE_DOMAIN))
        return self._sampler.draw_fourier(np.random.Generator(np.random.PCG64(seed)))

    def manifest(self, realization_id):
        self.draw_fourier(realization_id)
        f = self.frequencies_hz[self.active]
        return dict(schema="lisa-secondary-latent-v1", root_seed=self.root_seed,
                    realization_id=realization_id,
                    rng="NumPy PCG64/SeedSequence(root, realization_id, 0, noise domain)",
                    numpy_version=np.__version__, drivers=list(SECONDARY_CHANNELS),
                    psd_convention="one-sided fractional frequency per Hz",
                    sample_rate_hz=self.sample_axis.sample_rate_hz,
                    sample_count=self.sample_axis.sample_count, start_s=self.start_s,
                    positive_band_hz=[float(f[0]), float(f[-1])],
                    driver_psd_sha256=_digest(self.driver_psd))


class MovingSecondaryProjector:
    """Latent drivers through differentiated, noncommuting moving TDI paths.

    Harmonics are evaluated at their retarded epochs, without interpolation.
    The complete retarded support must fit in one latent period: periodic
    wrapping would correlate the two ends of the observation.
    """
    def __init__(self, draws, *, delays, observation_axis, observation_start_s,
                 generation, max_operator_bytes):
        if (not isinstance(draws, SecondaryNoiseDraws) or not isinstance(observation_axis, SampleAxis)
                or np.ndim(observation_start_s) != 0 or not np.isfinite(observation_start_s)):
            raise ValueError("invalid moving noise observation grid")
        if type(max_operator_bytes) is not int or max_operator_bytes < 0:
            raise ValueError("explicit nonnegative integer budget required")
        f = draws.frequencies_hz[draws.active]
        if f[-1] >= observation_axis.sample_rate_hz/2:
            raise ValueError("latent band must be strictly below observation Nyquist")
        t = float(observation_start_s)+np.arange(observation_axis.sample_count)/observation_axis.sample_rate_hz
        shape = (len(t), 3, len(f), len(SECONDARY_CHANNELS))
        if int(np.prod(shape))*16 > max_operator_bytes:
            raise MemoryError("noise operator exceeds budget")
        operator = np.zeros(shape, complex)
        earliest = t[0]
        for row in range(3):
            for sign, path in zip((1, -1), michelson_paths(row+1, generation)):
                chain = path_links(path)
                delay, jacobian = retarded_chain(delays, t, ())
                here = self._harmonics(f, t-delay-draws.start_s, sign*jacobian)
                for k, link in enumerate(chain):
                    i, reverse = LINKS.index(link), LINKS.index(link[::-1])
                    delay, jacobian = retarded_chain(delays, t, chain[:k+1])
                    after = self._harmonics(f, t-delay-draws.start_s, sign*jacobian)
                    operator[:, row, :, i] += here
                    operator[:, row, :, 6+i] += here
                    operator[:, row, :, 6+reverse] += after
                    here = after
                    earliest = min(earliest, float(np.min(t-delay)))
        period = draws.sample_axis.sample_count/draws.sample_axis.sample_rate_hz
        if earliest < draws.start_s or t[-1] >= draws.start_s+period:
            raise ValueError("latent noise period does not cover every retarded path")
        operator.setflags(write=False)
        self.draws, self.times_s, self.operator = draws, t, operator
        self.support_bounds_s = (earliest, float(t[-1]))

    @staticmethod
    def _harmonics(f, epochs, weight):
        return weight[:, None]*np.exp(2j*np.pi*epochs[:, None]*f)

    def draw_xyz(self, realization_id):
        n = self.draws.sample_axis.sample_count
        c = self.draws.draw_fourier(realization_id)[self.draws.active]*(2/n)
        return np.einsum("tifa,fa->ti", self.operator, c, optimize=True).real


@dataclass(frozen=True, eq=False)
class ObservationComponent:
    """One calibrated time record and the manifest of the draws behind it."""
    name: str
    contract: TimeVaryingFourierContract
    samples: np.ndarray
    manifest: dict

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("explicit component name required")
        if not isinstance(self.contract, TimeVaryingFourierContract):
            raise ValueError("explicit observation contract required")
        if np.iscomplexobj(self.samples):
            raise ValueError("real calibrated samples required")
        x = np.array(self.samples, dtype=float, copy=True)
        shape = (self.contract.geometry.sampling.sample_axis.sample_count, len(self.contract.channels))
        if x.shape != shape or not np.isfinite(x).all():
            raise ValueError("samples must match the declared time and channel axes")
        if any(key not in self.manifest for key in ("schema", "root_seed", "realization_id")):
            raise ValueError("manifest must identify its schema, root seed and realization")
        manifest = json.loads(json.dumps(self.manifest))
        x.setflags(write=False)
        object.__setattr__(self, "samples", x)
        object.__setattr__(self, "manifest", manifest)

    @property
    def stream(self):
        return tuple(self.manifest[k] for k in ("schema", "root_seed", "realization_id"))


@dataclass(frozen=True, eq=False)
class ObservationMixture:
    """Ordered sum of independent components sharing one exact contract."""
    components: tuple[ObservationComponent, ...]
    samples: np.ndarray = field(init=False)

    def __post_init__(self):
        parts = tuple(self.components)
        if not parts or any(not isinstance(p, ObservationComponent) for p in parts):
            raise ValueError("at least one observation component required")
        if any(p.contract != parts[0].contract for p in parts):
            raise ValueError("components differ in time grid, channels, calibration or observable")
        if len({p.name for p in parts}) != len(parts):
            raise ValueError("component names must be unique")
        if len({p.stream for p in parts}) != len(parts):
            raise ValueError("components share a random stream and are not independent")
        total = np.sum([p.samples for p in parts], axis=0)
        total.setflags(write=False)
        object.__setattr__(self, "components", parts)
        object.__setattr__(self, "samples", total)

    @property
    def contract(self):
        return self.components[0].contract

    def manifest(self):
        c = self.contract
        axis = c.geometry.sampling.sample_axis
        return dict(schema="lisa-observation-mixture-v1", time_grid_id=c.time_grid_id,
                    first_sample_index=c.first_sample_index, sample_rate_hz=axis.sample_rate_hz,
                    sample_count=axis.sample_count, channels=list(c.channels),
                    observable=c.observable.value, calibration_ids=list(c.calibration_ids),
                    samples_sha256=_digest(self.samples),
                    components=[dict(name=p.name, samples_sha256=_digest(p.samples), latent=p.manifest)
                                for p in self.components])


def _covariances(*matrices):
    out = [np.asarray(m, dtype=float) for m in matrices]
    n = len(out[0])
    if any(m.shape != (n, n) or not np.isfinite(m).all() for m in out):
        raise ValueError("expected finite square covariances of equal size")
    return out


def cross_power_std(first, second, rows):
    """Standard deviation of 2 sum_r a_r b_r, the cross term in band power.

    a and b are independent zero-mean Gaussian vectors with the given exact
    covariances; the cross term itself has zero mean.
    """
    a, b = _covariances(first, second)
    index = np.ix_(rows, rows)
    return float(2*np.sqrt(np.sum(a[index]*b[index])))


def gaussian_divergence(truth, model):
    """KL(truth || model) in nats: expected log-likelihood lost by the model.

    Rows are first scaled by the true standard deviations, so weak channels
    do not lose precision. A model that is not positive definite raises.
    """
    c, m = _covariances(truth, model)
    scale = np.sqrt(np.diag(c))
    c, m = (x/scale[:, None]/scale for x in (c, m))
    low = np.linalg.cholesky(m)
    half = np.linalg.solve(low, c-m)
    # Eigenvalues of M^-1 C - 1: no cancellation when both nearly agree.
    x = np.linalg.eigvalsh(np.linalg.solve(low, half.T))
    if x[0] <= -1:
        raise ValueError("true covariance is not positive definite")
    return float(.5*np.sum(x-np.log1p(x)))
