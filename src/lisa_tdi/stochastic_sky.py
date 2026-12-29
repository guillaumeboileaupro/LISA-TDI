# SPDX-License-Identifier: GPL-3.0-only
"""Independent sky/polarization strain draws and native LISA projection.

The latent periodic strain is defined at the coordinate origin of the
supplied ephemeris. Its total one-sided strain PSD is summed over both
polarizations and all solid angles. A quadrature cell d and either
polarization have PSD S_h * w_d/(8*pi), independently. No covariance of
already projected channels is factorized to simulate these observations.
"""
from dataclasses import dataclass, field
import hashlib

import numpy as np

from gw_core.contracts import FrequencyAxis, SampleAxis
from gw_core.stochastic import IndependentSpectrumSampler
from .native_broadband import NativeGeometry, NativeStrain
from .plane_wave import PolarizationFrame
from .sky_response import SkyQuadrature


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _workers(value):
    if not 1 <= _positive_int(value, "workers") <= 256:
        raise ValueError("workers outside [1,256]")
    return value


def _generation(value):
    if type(value) is not int or value not in (1,2):
        raise ValueError("TDI generation must be 1 or 2")
    return value


def _digest(*arrays):
    hash_ = hashlib.sha256()
    for array in arrays:
        hash_.update(np.ascontiguousarray(array, dtype="<f8").tobytes())
    return hash_.hexdigest()


@dataclass(frozen=True, eq=False)
class IsotropicSkyDraws:
    """Versioned independent strain realization contract on a finite rFFT grid."""
    sample_axis: SampleAxis
    strain_start_s: float
    total_strain_psd: np.ndarray
    sky: SkyQuadrature
    root_seed: int
    frequencies: FrequencyAxis = field(init=False)
    _sampler: IndependentSpectrumSampler = field(init=False, repr=False)
    _f: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        if (not isinstance(self.sample_axis, SampleAxis) or self.sample_axis.sample_count < 3
                or not isinstance(self.sky, SkyQuadrature)
                or type(self.root_seed) is not int or self.root_seed < 0
                or np.ndim(self.strain_start_s) != 0 or np.iscomplexobj(self.strain_start_s)
                or not np.isfinite(self.strain_start_s)
                or np.iscomplexobj(self.total_strain_psd)):
            raise ValueError("invalid latent sky grid, seed or strain PSD")
        n, fs = self.sample_axis.sample_count, self.sample_axis.sample_rate_hz
        f = np.fft.rfftfreq(n, 1/fs)
        psd = np.array(self.total_strain_psd, dtype=float, copy=True)
        if (psd.shape != f.shape or not np.isfinite(psd).all() or np.any(psd < 0)
                or psd[0] != 0 or (n%2 == 0 and psd[-1] != 0)):
            raise ValueError("positive interior one-sided strain PSD; DC/Nyquist must be zero")
        frequencies = FrequencyAxis(tuple(f))
        # One shared diagonal template, scaled per independently seeded node.
        # The physical weights are applied once, not again during projection.
        sampler = IndependentSpectrumSampler(frequencies, ("plus","cross"), "strain",
                                              np.column_stack((psd,psd)), self.sample_axis)
        psd.setflags(write=False)
        f.setflags(write=False)
        object.__setattr__(self,"frequencies",frequencies)
        object.__setattr__(self,"total_strain_psd",psd)
        object.__setattr__(self,"_sampler",sampler)
        object.__setattr__(self,"_f",f)

    def _identity(self, realization_id, node):
        if (type(realization_id) is not int or not 0 <= realization_id < 2**32
                or type(node) is not int or not 0 <= node < len(self.sky.k) or node >= 2**32):
            raise ValueError("invalid realization or sky node identity")
        return np.random.SeedSequence(self.root_seed, spawn_key=(realization_id,node))

    def draw_node(self, realization_id: int, node: int) -> np.ndarray:
        """Unnormalized strain rFFT coefficients (frequency, plus/cross)."""
        rng = np.random.Generator(np.random.PCG64(self._identity(realization_id,node)))
        return self._sampler.draw_fourier(rng)*np.sqrt(self.sky.weights[node]/(8*np.pi))

    def manifest(self, realization_id: int) -> dict:
        self._identity(realization_id,0)
        active = self._f[self.total_strain_psd > 0]
        return dict(schema="lisa-sky-latent-v1", root_seed=self.root_seed,
                    realization_id=realization_id, rng="NumPy PCG64/SeedSequence(root, realization_id, node)",
                    numpy_version=np.__version__, strain_origin="ephemeris coordinate origin",
                    polarization_convention="right-handed (u,v,k), k propagation",
                    psd_convention="total one-sided strain PSD, summed sky and polarizations",
                    node_psd_fraction="solid_angle_sr/(8*pi) per polarization",
                    strain_sample_rate_hz=self.sample_axis.sample_rate_hz,
                    strain_sample_count=self.sample_axis.sample_count, strain_start_s=float(self.strain_start_s),
                    positive_band_hz=[float(active[0]),float(active[-1])] if len(active) else None,
                    total_strain_psd_sha256=_digest(self.total_strain_psd),
                    sky_sha256=_digest(self.sky.k,self.sky.u,self.sky.v,self.sky.weights),
                    sky_nodes=len(self.sky.k))


class FrozenSkyTransfer:
    """Native retarded geometry transfer at one epoch, absolute source phase."""
    def __init__(self, frequencies_hz, *, geometry, epoch_s, sky, generation,
                 workers=1, max_transfer_bytes):
        if not isinstance(geometry,NativeGeometry) or not isinstance(sky,SkyQuadrature):
            raise ValueError("expected native geometry and sky quadrature")
        if np.iscomplexobj(frequencies_hz) or np.iscomplexobj(epoch_s) or np.ndim(epoch_s)!=0:
            raise ValueError("expected real frequency grid and scalar epoch")
        f=np.asarray(frequencies_hz,dtype=float)
        if (f.ndim!=1 or not f.size or not np.isfinite(f).all() or np.any(f<0)
                or np.any(np.diff(f)<=0) or not np.isfinite(epoch_s)):
            raise ValueError("invalid frozen frequency/epoch")
        from lisa_tdi_native import NativeFrozenSkyTransfer
        self._shape=(len(f),len(sky.k),2)
        nodes=[(k.tolist(),u.tolist(),v.tolist(),float(w)) for k,u,v,w in
               zip(sky.k,sky.u,sky.v,sky.weights)]
        self._native=NativeFrozenSkyTransfer(geometry._native,float(epoch_s),f.tolist(),
            nodes,_generation(generation),_workers(workers),_positive_int(max_transfer_bytes,"max_transfer_bytes"))

    @property
    def transfer_bytes(self):
        return self._native.transfer_bytes

    def project(self, coefficients, *, workers=1):
        """Project already weighted latent coefficients; no further sky weights."""
        values=np.asarray(coefficients,dtype="<c16",order="C")
        if values.shape!=self._shape or not np.isfinite(values).all():
            raise ValueError("expected finite (frequency,sky,polarization) coefficients")
        raw=self._native.project(values.tobytes(order="C"),_workers(workers))
        if len(raw)!=self._shape[0]*3*16:
            raise RuntimeError("native frozen transfer returned invalid byte count")
        return np.frombuffer(raw,dtype="<c16").reshape(self._shape[0],3)


class FrozenSkyProjector:
    """Exact finite periodic frozen-response projection of independent sky modes."""
    def __init__(self, draws, *, geometry, epoch_s, generation, workers=1,
                 max_transfer_bytes, max_latent_bytes):
        if not isinstance(draws,IsotropicSkyDraws):
            raise ValueError("expected independent sky draws")
        self.draws=draws
        self.active=np.flatnonzero(draws.total_strain_psd>0)
        self.active.setflags(write=False)
        self.max_latent_bytes=_positive_int(max_latent_bytes,"max_latent_bytes")
        # Count both contiguous complex coefficient array and its immutable
        # bytes copy at the Python/numeric boundary (excluding per-node scratch).
        if len(self.active)*len(draws.sky.k)*2*16*2 > self.max_latent_bytes:
            raise ValueError("frozen latent coefficient budget exceeded")
        self.transfer=None
        if len(self.active):
            self.transfer=FrozenSkyTransfer(draws._f[self.active],geometry=geometry,
                epoch_s=epoch_s,sky=draws.sky,generation=generation,workers=workers,
                max_transfer_bytes=max_transfer_bytes)
        else:
            # Even a zero-signal contract must have valid named inputs.
            if not isinstance(geometry,NativeGeometry) or not np.isfinite(epoch_s):
                raise ValueError("expected native geometry and finite epoch")
            _generation(generation)
            _workers(workers)
            _positive_int(max_transfer_bytes,"max_transfer_bytes")

    def draw_fourier(self, realization_id, *, workers=1):
        self.draws._identity(realization_id,0)
        _workers(workers)
        out=np.zeros((len(self.draws._f),3),complex)
        if self.transfer is None:
            return out
        latent=np.empty((len(self.active),len(self.draws.sky.k),2),complex)
        for node in range(len(self.draws.sky.k)):
            latent[:,node,:]=self.draws.draw_node(realization_id,node)[self.active]
        out[self.active]=self.transfer.project(latent,workers=workers)
        return out

    def draw_time_series(self, realization_id, *, workers=1):
        return np.fft.irfft(self.draw_fourier(realization_id,workers=workers),
                            n=self.draws.sample_axis.sample_count,axis=0)


class MovingSkyProjector:
    """Native moving-arm response of independently drawn, sampled sky strain.

    Retarded geometry is cached once for a bounded segment; one sky node is
    generated and projected at a time. No periodic wrapping or extrapolation
    of source support is allowed. FFT synthesis is on the latent grid with
    analytic harmonic derivatives; the native Hermite strain evaluator and
    retarded path secants produce each directional response.
    """
    def __init__(self, draws, *, geometry, observation_axis, observation_start_s,
                 generation, workers=1, max_geometry_bytes):
        if (not isinstance(draws,IsotropicSkyDraws) or not isinstance(geometry,NativeGeometry)
                or not isinstance(observation_axis,SampleAxis) or observation_axis.sample_count<2
                or np.ndim(observation_start_s)!=0 or np.iscomplexobj(observation_start_s)
                or not np.isfinite(observation_start_s)):
            raise ValueError("invalid moving sky observation grid")
        active=draws._f[draws.total_strain_psd>0]
        if len(active) and active[-1]>=observation_axis.sample_rate_hz/2:
            raise ValueError("latent strain band must be strictly below observation Nyquist")
        _generation(generation)
        self.draws=draws
        self.observation_axis=observation_axis
        self.observation_start_s=float(observation_start_s)
        self.generation=generation
        self.times_s=self.observation_start_s+np.arange(observation_axis.sample_count)/observation_axis.sample_rate_hz
        self.times_s.setflags(write=False)
        from lisa_tdi_native import NativePreparedSkyPaths
        self._paths=NativePreparedSkyPaths(geometry._native,self.times_s.tolist(),generation,
            _workers(workers),_positive_int(max_geometry_bytes,"max_geometry_bytes"))
        self.support_bounds_s=tuple(self._paths.support_bounds())
        stop=draws.strain_start_s+(draws.sample_axis.sample_count-1)/draws.sample_axis.sample_rate_hz
        if draws.strain_start_s>self.support_bounds_s[0] or stop<self.support_bounds_s[1]:
            raise ValueError("latent strain grid does not cover every retarded sky path")

    @property
    def geometry_bytes(self):
        return self._paths.geometry_bytes

    def draw_xyz(self, realization_id, *, workers=1):
        self.draws._identity(realization_id,0)
        _workers(workers)
        n=self.draws.sample_axis.sample_count
        dt=1/self.draws.sample_axis.sample_rate_hz
        omega=2j*np.pi*self.draws._f[:,None]
        total=np.zeros((len(self.times_s),3))
        correction=np.zeros_like(total)
        for node,(u,v,k) in enumerate(zip(self.draws.sky.u,self.draws.sky.v,self.draws.sky.k)):
            coeff=self.draws.draw_node(realization_id,node)
            h=np.fft.irfft(coeff,n=n,axis=0)
            dh=np.fft.irfft(omega*coeff,n=n,axis=0)
            strain=NativeStrain(h,start_s=self.draws.strain_start_s,cadence_s=dt,derivatives=dh)
            y,valid=self._paths.response(strain._native,u.tolist(),v.tolist(),k.tolist(),workers)
            term=np.asarray(y,dtype=float)
            if not np.asarray(valid,dtype=bool).all() or not np.isfinite(term).all():
                raise ValueError("unsupported retarded sky response; no padding applied")
            # Fixed-order compensated accumulation across independent sky nodes.
            delta=term-correction
            updated=total+delta
            correction=(updated-total)-delta
            total=updated
        if not np.isfinite(total).all():
            raise ValueError("nonfinite projected sky realization")
        return total
