# SPDX-License-Identifier: GPL-3.0-only
"""Finite-arm plane-wave response on retarded Euclidean spacecraft orbits.

Leading-order GW fractional-frequency response (no velocity-dependent
GW corrections), with the sender-receiver labels of this package, not the
receiver-sender labels in the DDPC reference.
"""
from dataclasses import dataclass

import numpy as np

from .ephemeris import C_M_S, GeometricDelays
from .michelson import michelson_paths, path_links
from .optical_links import LINKS


@dataclass(frozen=True)
class PolarizationFrame:
    """Right-handed Cartesian (u, v, k); k is propagation, not sky direction.

    Coordinates and phase origin are those of the supplied ephemeris.
    The tensors are e_plus = uu-vv and e_cross = uv+vu.
    """
    u: np.ndarray
    v: np.ndarray
    k: np.ndarray

    def __post_init__(self):
        raw = (self.u, self.v, self.k)
        if any(np.iscomplexobj(x) for x in raw):
            raise ValueError("real polarization vectors required")
        frame = np.array(raw, dtype=float, copy=True)
        if (frame.shape != (3, 3) or not np.isfinite(frame).all()
                or not np.allclose(frame @ frame.T, np.eye(3), atol=1e-12, rtol=0)
                or not np.allclose(np.cross(frame[0], frame[1]), frame[2],
                                  atol=1e-12, rtol=0)):
            raise ValueError("expected right-handed orthonormal polarization frame")
        frame.setflags(write=False)
        for name, vector in zip(("u", "v", "k"), frame):
            object.__setattr__(self, name, vector)


def _inputs(times_s, frequency_hz, geometry, frame):
    if (np.iscomplexobj(times_s) or np.iscomplexobj(frequency_hz)
            or np.ndim(frequency_hz) != 0):
        raise ValueError("real reception times and scalar frequency required")
    t = np.asarray(times_s, dtype=float)
    f = float(frequency_hz)
    if (t.ndim != 1 or t.size == 0 or not np.isfinite(t).all()
            or not np.isfinite(f) or f < 0
            or not isinstance(geometry, GeometricDelays)
            or not isinstance(frame, PolarizationFrame)):
        raise ValueError("invalid plane-wave response inputs")
    return t, f


def _link_geometry(t, geometry, link, tau):
    s, r = (int(i)-1 for i in link)
    receive, _ = geometry.spacecraft[r].state(t)
    emit, _ = geometry.spacecraft[s].state(t-tau)
    n = receive-emit
    n /= np.linalg.norm(n, axis=-1)[:, None]
    return receive, n


def _link(t, f, geometry, frame, link, tau):
    receive, n = _link_geometry(t, geometry, link, tau)
    nu, nv = n @ frame.u, n @ frame.v
    pattern = np.column_stack((nu**2-nv**2, 2*nu*nv))
    # Stable 1-k.n even when nearly parallel. Eliminate the removable
    # singularity analytically (rather than dividing by 1-k.n).
    delta = tau * np.sum((n-frame.k)**2, axis=-1)/2
    mid = t-(receive @ frame.k)/C_M_S-delta/2
    with np.errstate(over="ignore", invalid="ignore"):
        factor = (-1j*np.pi*f*tau*np.sinc(f*delta)
                  * np.exp(2j*np.pi*f*mid))
        response = factor[:, None]*pattern
    if not np.isfinite(response).all():
        raise ValueError("plane-wave response outside floating-point range")
    return response


def link_response(times_s: np.ndarray, frequency_hz: float, *,
                  geometry: GeometricDelays,
                  frame: PolarizationFrame) -> np.ndarray:
    """Return analytic response y[t,link,plus/cross] to unit strain harmonics.

    The output includes the carrier exp(+2 pi i f t), including the
    origin-to-constellation phase. Real physical data are Re(y @ h),
    where h contains complex strain amplitudes. Units: y/strain. This
    is not a time-independent Fourier transfer or a stationary PSD.
    """
    t, f = _inputs(times_s, frequency_hz, geometry, frame)
    result = np.empty((len(t), 6, 2), dtype=complex)
    for i, link in enumerate(LINKS):
        tau, _ = geometry.at(link, t)
        result[:, i] = _link(t, f, geometry, frame, link, tau)
    return result


def xyz_response(times_s: np.ndarray, frequency_hz: float, *,
                 geometry: GeometricDelays, frame: PolarizationFrame,
                 generation: int) -> np.ndarray:
    """Direct analytic XYZ harmonic response y[t,channel,polarization].

    Evaluate each one-way response at its actual retarded reception time
    using the generation-specific path and fractional-frequency Jacobian.
    No interpolation of link samples, no extrapolation of ephemerides.
    The link GW response omits physical O(v/c) corrections; delay-chain
    Jacobians are nevertheless applied exactly for the declared model.
    """
    t, f = _inputs(times_s, frequency_hz, geometry, frame)
    out = np.zeros((len(t), 3, 2), dtype=complex)
    for i, sign, q, _, tau, jac, link in _retarded_terms(t, geometry, generation):
        out[:, i] += sign*jac[:, None]*_link(q, f, geometry, frame, link, tau)
    if not np.isfinite(out).all():
        raise ValueError("TDI plane-wave response outside floating-point range")
    return out


def _retarded_terms(t, geometry, generation):
    """Yield path terms with stable accumulated offset and exact rate product."""
    for i in range(3):
        for sign, path in zip((1, -1), michelson_paths(i+1, generation)):
            offset = np.zeros_like(t)
            jac = np.ones_like(t)
            for link in path_links(path):
                q = t-offset
                tau, rate = geometry.at(link, q)
                yield i, sign, q, offset, tau, jac, link
                offset += tau
                jac *= 1-rate
