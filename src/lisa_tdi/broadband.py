# SPDX-License-Identifier: GPL-3.0-only
"""Retarded finite-arm response for sampled real two-polarization strain."""
from dataclasses import dataclass

import numpy as np

from .ephemeris import C_M_S
from .optical_links import LINKS
from .plane_wave import _inputs, _link_geometry, _retarded_terms


class SampledStrain:
    """Uniform h_plus/h_cross samples with an optional analytic derivative.

    Cubic Hermite interpolation; absent derivatives use second-order finite
    differences. No extrapolation. Units: seconds, strain, strain/s.
    """
    def __init__(self, values, *, start_s, cadence_s, derivatives=None):
        if any(np.iscomplexobj(x) for x in (values, start_s, cadence_s, derivatives)):
            raise ValueError("real strain samples and grid required")
        h = np.array(values, dtype=float, copy=True)
        start, dt = float(start_s), float(cadence_s)
        if (h.ndim != 2 or h.shape[1] != 2 or len(h) < 3
                or not np.isfinite(h).all() or not np.isfinite(start)
                or not np.isfinite(dt) or dt <= 0):
            raise ValueError("invalid strain grid")
        m = (np.gradient(h, dt, axis=0, edge_order=2) if derivatives is None
             else np.array(derivatives, dtype=float, copy=True))
        if m.shape != h.shape or not np.isfinite(m).all():
            raise ValueError("invalid strain derivatives")
        self.start_s, self.cadence_s = start, dt
        self._n = len(h)
        b = dt*m[:-1]
        d = h[1:]-h[:-1]
        self._coeff = np.stack((h[:-1], b, 3*d-2*b-dt*m[1:],
                                -2*d+b+dt*m[1:]), axis=1)
        if not np.isfinite(self._coeff).all():
            raise ValueError("strain interpolation outside floating-point range")
        self._coeff.setflags(write=False)
        # Integral of whole cells, in units of the cadence, for mean().
        whole = self._coeff[:, 0]+self._coeff[:, 1]/2+self._coeff[:, 2]/3+self._coeff[:, 3]/4
        self._cumulative = np.concatenate((np.zeros((1, 2)), np.cumsum(whole, axis=0)))
        self._cumulative.setflags(write=False)

    def mean_derivative(self, right_s, duration_s):
        """Return [h(right)-h(right-duration)]/duration and support mask.

        Use a polynomial secant rather than subtracting nearby strains.
        Split at a knot for adjacent pieces; the zero-duration value is
        the analytic derivative of the interpolant.
        """
        right, duration = np.broadcast_arrays(np.asarray(right_s, dtype=float),
                                               np.asarray(duration_s, dtype=float))
        q = (right-self.start_s)/self.cadence_s
        d = duration/self.cadence_s
        left = q-d
        valid = (np.isfinite(q) & np.isfinite(d) & (d >= 0)
                 & (left >= 0) & (q <= self._n-1))
        out = np.full(q.shape+(2,), np.nan)
        q, l, d = q[valid], left[valid], d[valid]
        i = np.minimum(q.astype(int), self._n-2)
        j = np.minimum(l.astype(int), self._n-2)
        u, v = q-i, l-j
        c, a = self._coeff[i], self._coeff[j]

        def secant(coeff, x, y):
            return (coeff[:, 1]+coeff[:, 2]*(x+y)[:, None]
                    +coeff[:, 3]*(x*x+x*y+y*y)[:, None])

        result = np.empty((len(q), 2))
        same = i == j
        result[same] = secant(c[same], u[same], v[same])
        adjacent = i == j+1
        if np.any(adjacent):
            x, y = u[adjacent], v[adjacent]
            # Form the weights from the right-hand fractional coordinate and
            # actual interval, not a subtraction of nearly equal large times.
            w = np.clip(x/d[adjacent], 0, 1)[:, None]
            result[adjacent] = (w*secant(c[adjacent], x, np.zeros_like(x))
                                +(1-w)*secant(a[adjacent], np.ones_like(y), y))
        far = ~(same | adjacent)
        if np.any(far):
            def evaluate(coeff, x):
                x = x[:, None]
                return ((coeff[:, 3]*x+coeff[:, 2])*x+coeff[:, 1])*x+coeff[:, 0]
            result[far] = (evaluate(c[far], u[far])-evaluate(a[far], v[far]))/d[far, None]
        out[valid] = result/self.cadence_s
        if not np.isfinite(out[valid]).all():
            raise ValueError("strain response outside floating-point range")
        return out, valid

    def mean(self, right_s, duration_s):
        """Return the mean of h over [right-duration, right] and support mask.

        Exact for the interpolant; the zero-duration value is h(right).
        """
        right, duration = np.broadcast_arrays(np.asarray(right_s, dtype=float),
                                               np.asarray(duration_s, dtype=float))
        q = (right-self.start_s)/self.cadence_s
        d = duration/self.cadence_s
        left = q-d
        valid = (np.isfinite(q) & np.isfinite(d) & (d >= 0)
                 & (left >= 0) & (q <= self._n-1))
        out = np.full(q.shape+(2,), np.nan)
        q, l = q[valid], left[valid]
        i = np.minimum(q.astype(int), self._n-2)
        j = np.minimum(l.astype(int), self._n-2)
        u, v = q-i, l-j

        def average(coeff, x, y):
            x, y = x[:, None], y[:, None]
            return (coeff[:, 0]+coeff[:, 1]*(x+y)/2+coeff[:, 2]*(x*x+x*y+y*y)/3
                    +coeff[:, 3]*(x+y)*(x*x+y*y)/4)

        result = np.empty((len(q), 2))
        same = i == j
        result[same] = average(self._coeff[i[same]], u[same], v[same])
        i, j, u, v = (a[~same] for a in (i, j, u, v))
        # Lengths of the partial and whole cells, never a small difference.
        length = u+(i-j-1)+(1-v)
        result[~same] = (u[:, None]*average(self._coeff[i], u, np.zeros_like(u))
                         +(1-v)[:, None]*average(self._coeff[j], np.ones_like(v), v)
                         +(self._cumulative[i]-self._cumulative[j+1]))/length[:, None]
        out[valid] = result
        return out, valid


@dataclass(frozen=True)
class StrainResponse:
    values: np.ndarray
    valid: np.ndarray
    channels: tuple[str, ...]


def _link(t, geometry, frame, strain, link, tau):
    receive, n = _link_geometry(t, geometry, link, tau)
    nu, nv = n@frame.u, n@frame.v
    pattern = np.column_stack((nu**2-nv**2, 2*nu*nv))
    delta = tau*np.sum((n-frame.k)**2, axis=-1)/2
    mean, valid = strain.mean_derivative(t-receive@frame.k/C_M_S, delta)
    return -tau/2*np.sum(pattern*mean, axis=-1), valid


def link_strain_response(times_s, *, geometry, frame, strain):
    """Six one-way fractional-frequency data streams, invalid strain support NaN."""
    t, _ = _inputs(times_s, 0, geometry, frame)
    if not isinstance(strain, SampledStrain):
        raise ValueError("expected SampledStrain")
    y = np.empty((len(t), 6))
    valid = np.empty(y.shape, dtype=bool)
    for i, link in enumerate(LINKS):
        tau, _ = geometry.at(link, t)
        y[:, i], valid[:, i] = _link(t, geometry, frame, strain, link, tau)
    return StrainResponse(y, valid, LINKS)


def xyz_strain_response(times_s, *, geometry, frame, strain, generation):
    """Evaluate every path term at its own retarded time; mask common support."""
    t, _ = _inputs(times_s, 0, geometry, frame)
    if not isinstance(strain, SampledStrain):
        raise ValueError("expected SampledStrain")
    y = np.zeros((len(t), 3))
    valid = np.ones(y.shape, dtype=bool)
    for i, sign, q, _, tau, jac, link in _retarded_terms(t, geometry, generation):
        term, supported = _link(q, geometry, frame, strain, link, tau)
        valid[:, i] &= supported
        y[:, i] += sign*jac*np.where(supported, term, 0.)
    y[~valid] = np.nan
    return StrainResponse(y, valid, ("X", "Y", "Z"))
