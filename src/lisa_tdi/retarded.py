# SPDX-License-Identifier: GPL-3.0-only
"""Retarded operators in the sender-receiver link convention.

D_ij x(t) = x(t-tau_ij(t)), i sends and j receives.
A frequency delay includes the derivative of the retarded time.
No extrapolation, endpoint padding or periodic wrapping is permitted.
"""
from dataclasses import dataclass
from math import comb
from typing import Protocol

import numpy as np

from .optical_links import LINKS


class Delays(Protocol):
    def at(self, link: str, times_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return light times in seconds and their receiver-time derivatives."""


@dataclass(frozen=True)
class TabulatedDelays:
    """Cubic Hermite interpolation of six light times and supplied derivatives.

    The time coordinate must be common to every link and to all measurements.
    Use a local epoch (seconds) to avoid subtracting light times from large
    absolute timestamps. The table covers the complete retarded support.
    """
    times_s: np.ndarray
    light_times_s: np.ndarray
    light_time_rates: np.ndarray

    def __post_init__(self):
        if any(np.iscomplexobj(x) for x in (self.times_s,self.light_times_s,self.light_time_rates)):
            raise ValueError("real delay coordinates required")
        t = np.array(self.times_s, dtype=float, copy=True)
        d = np.array(self.light_times_s, dtype=float, copy=True)
        v = np.array(self.light_time_rates, dtype=float, copy=True)
        if (t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all()
                or not np.all(np.diff(t) > 0) or d.shape != (len(t), 6)
                or v.shape != d.shape or not np.isfinite(d).all()
                or not np.isfinite(v).all() or np.any(d <= 0) or np.any(v >= 1)):
            raise ValueError("invalid directed light-time table")
        for a in (t, d, v):
            a.setflags(write=False)
        object.__setattr__(self, "times_s", t)
        object.__setattr__(self, "light_times_s", d)
        object.__setattr__(self, "light_time_rates", v)

    def at(self, link: str, times_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if link not in LINKS:
            raise ValueError("expected sender-receiver link")
        q = np.asarray(times_s, dtype=float)
        if not np.all(np.isfinite(q) & (q >= self.times_s[0]) & (q <= self.times_s[-1])):
            raise ValueError("light-time query outside ephemeris support")
        i = np.clip(np.searchsorted(self.times_s, q, side="right")-1,
                    0, len(self.times_s)-2)
        h = self.times_s[i+1]-self.times_s[i]
        u = (q-self.times_s[i])/h
        j = LINKS.index(link)
        a, b = self.light_times_s[i,j], self.light_times_s[i+1,j]
        va, vb = self.light_time_rates[i,j], self.light_time_rates[i+1,j]
        # Center polynomial at a, retaining small variations separately.
        delta = b-a
        c2 = 3*delta-h*(2*va+vb)
        c3 = -2*delta+h*(va+vb)
        delay = a+u*(h*va+u*(c2+u*c3))
        rate = va+u*(2*c2+3*u*c3)/h
        if not np.all(np.isfinite(delay) & (delay > 0) & np.isfinite(rate) & (rate < 1)):
            raise ValueError("invalid interpolated light time or derivative")
        return delay, rate


def retarded_chain(model: Delays, times_s: np.ndarray, chain: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Return accumulated delay and derivative of the final retarded time.

    The outermost operator appears first: (D_ab D_cd)x evaluates tau_cd
    at t-tau_ab(t). Compute the accumulated offset independently of the
    absolute time coordinate. For frequency measurements the second return
    value is the product of successive (1-dtau/dt) evaluated at retarded times.
    """
    t = np.asarray(times_s, dtype=float)
    if not np.isfinite(t).all():
        raise ValueError("nonfinite reception time")
    delay = np.zeros_like(t)
    jacobian = np.ones_like(t)
    for link in chain:
        if link not in LINKS:
            raise ValueError("expected sender-receiver link")
        one_way, rate = model.at(link, t-delay)
        if not np.all(np.isfinite(one_way) & (one_way > 0)
                      & np.isfinite(rate) & (rate < 1)):
            raise ValueError("invalid retarded light time")
        delay += one_way
        jacobian *= 1-rate
    return delay, jacobian


def fractional_samples(values: np.ndarray, coordinates: np.ndarray, *, degree: int,
                       base: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Locally centered barycentric Lagrange interpolation at sample indices.

    Odd degree 3..31, one interpolation per final retarded sample. Exact
    sample-grid points are returned without interpolation. Off-grid queries
    require a complete stencil; invalid samples are NaN with a false mask.
    No unquantified extrapolation or circular FFT boundary assumptions.

    With integer base, coordinates are offsets from these indices. Use it for
    delays: the fractional part then keeps the precision of the delay, instead
    of losing one bit each time the record length doubles.
    """
    if type(degree) is not int or degree < 3 or degree > 31 or degree % 2 != 1:
        raise ValueError("interpolation degree must be odd, 3..31")
    if np.iscomplexobj(values) or np.iscomplexobj(coordinates):
        raise ValueError("real sample values and coordinates required")
    x = np.asarray(values, dtype=float)
    q = np.asarray(coordinates, dtype=float)
    origin = np.zeros(q.shape, dtype=np.int64) if base is None else np.asarray(base)
    if (x.ndim != 1 or q.ndim != 1 or len(x) <= degree or not np.isfinite(x).all()
            or not np.isfinite(q).all() or origin.shape != q.shape or origin.dtype.kind not in "iu"):
        raise ValueError("invalid finite sample array or query")
    out = np.full(q.shape, np.nan)
    # Only cast values near the record to integers.
    near = (q >= -origin-1.) & (q <= len(x)-origin.astype(float))
    safe = np.where(near, q, 0)
    whole = np.floor(safe)
    fractional = safe-whole
    center = origin.astype(np.int64)+whole.astype(np.int64)
    valid = near & (center >= 0) & (center+(fractional > 0) <= len(x)-1)
    exact = valid & (fractional == 0)
    out[exact] = x[center[exact]]
    start = center-degree//2
    interior = valid & ~exact & (start >= 0) & (start+degree < len(x))
    if np.any(interior):
        # O(N) memory: build each barycentric term without an N x degree matrix.
        u = fractional[interior]
        j0 = start[interior]
        numerator = np.zeros_like(u)
        denominator = np.zeros_like(u)
        for k in range(degree+1):
            term = ((-1)**k*comb(degree,k))/(u-(k-degree//2))
            numerator += term*x[j0+k]
            denominator += term
        out[interior] = numerator/denominator
    return out, exact | interior
