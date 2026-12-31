# SPDX-License-Identifier: GPL-3.0-only
"""Barycentric states, relativistic light times and proper pseudoranges.

Reference model at order 1/c^2 in the barycentric celestial frame, in TCB:
light time with Shapiro delay, spacecraft proper times and the pseudorange
between two spacecraft clocks. The GW response and TDI kernels keep taking a
geometry; this module says what separates it from the one a clock measures.
"""
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .ephemeris import C_M_S, GeometricDelays, HermiteOrbit
from .optical_links import LINKS

# Defining rate between TCB and TDB, IAU 2006 Resolution B3.
L_B = 1.550519768e-8


def tcb_compatible(states):
    """Scale (t, position, velocity) from TDB- to TCB-compatible lengths.

    Times must already be TCB. Lengths grow by 1/(1-L_B); a velocity is the
    same number in both systems, since lengths and times scale together.
    """
    t, position, velocity = states
    return t, np.asarray(position)/(1-L_B), velocity


def barycentric(states, sun: HermiteOrbit):
    """Move heliocentric (t, position, velocity) to the frame of the Sun's orbit."""
    t, position, velocity = states
    origin, drift = sun.state(t)
    return t, position+origin, velocity+drift


@dataclass(frozen=True)
class Body:
    """Point mass: GM in m^3/s^2 and its orbit in the frame of the spacecraft."""
    gm: float
    orbit: HermiteOrbit

    def __post_init__(self):
        if not np.isfinite(self.gm) or self.gm <= 0 or not isinstance(self.orbit, HermiteOrbit):
            raise ValueError("positive GM and an orbit required")


def _bodies(bodies: Sequence[Body]):
    bodies = tuple(bodies)
    if not bodies or not all(isinstance(b, Body) for b in bodies):
        raise ValueError("at least one Body required")
    return bodies


class ProperClock:
    """Proper time minus TCB of one spacecraft, zero at a chosen TCB time.

    d(proper-TCB)/dt = -(sum GM/r + v^2/2)/c^2, integrated by ten-point
    Gauss-Legendre panels: independent of any spline of the rate.
    """
    def __init__(self, orbit: HermiteOrbit, bodies: Sequence[Body], *, zero_s: float,
                 start_s: float, stop_s: float, panel_s: float = 86400.):
        if not start_s <= zero_s <= stop_s or not start_s < stop_s or not panel_s > 0:
            raise ValueError("expected start <= zero <= stop and a positive panel")
        self._orbit, self._bodies = orbit, _bodies(bodies)
        count = int(np.ceil((stop_s-start_s)/panel_s))
        self._edges = np.linspace(start_s, stop_s, count+1)
        self._nodes, self._weights = np.polynomial.legendre.leggauss(10)
        steps = self._integral(self._edges[:-1], self._edges[1:])
        self._cumulative = np.concatenate(([0.], np.cumsum(steps)))
        self._zero = 0.
        self._zero = float(self.deviation(np.array([zero_s]))[0])

    def rate(self, times_s):
        """d(proper-TCB)/dt."""
        t = np.asarray(times_s, dtype=float)
        x, v = self._orbit.state(t)
        potential = sum(b.gm/np.linalg.norm(x-b.orbit.state(t)[0], axis=-1) for b in self._bodies)
        return -(potential+np.sum(v*v, axis=-1)/2)/C_M_S**2

    def _integral(self, left, right):
        half = (right-left)/2
        t = left[:, None]+half[:, None]*(1+self._nodes)
        return half*(self.rate(t.ravel()).reshape(t.shape) @ self._weights)

    def deviation(self, times_s):
        """Proper time minus TCB, in seconds."""
        t = np.asarray(times_s, dtype=float)
        if t.ndim != 1 or not np.all((t >= self._edges[0]) & (t <= self._edges[-1])):
            raise ValueError("clock extrapolation is not allowed")
        i = np.clip(np.searchsorted(self._edges, t, side="right")-1, 0, len(self._edges)-2)
        return self._cumulative[i]+self._integral(self._edges[i], t)-self._zero


def shapiro_delay(emission_m, reception_m, bodies_m, gms):
    """First-order Shapiro delay in seconds, bodies fixed during the flight."""
    distance = np.linalg.norm(reception_m-emission_m, axis=-1)
    total = np.zeros_like(distance)
    for position, gm in zip(bodies_m, gms, strict=True):
        near = (np.linalg.norm(emission_m-position, axis=-1)
                + np.linalg.norm(reception_m-position, axis=-1))
        total += 2*gm/C_M_S**3*np.log1p(2*distance/(near-distance))
    return total


@dataclass(frozen=True)
class RelativisticDelays:
    """Light times and pseudoranges at TCB reception times, one body list for all.

    Links are sender-receiver labels, as in GeometricDelays.
    """
    geometry: GeometricDelays
    bodies: tuple[Body, ...]

    def __post_init__(self):
        if not isinstance(self.geometry, GeometricDelays):
            raise ValueError("GeometricDelays required")
        object.__setattr__(self, "bodies", _bodies(self.bodies))

    def shapiro(self, link: str, times_s):
        if link not in LINKS:
            raise ValueError("invalid sender-receiver link")
        t = np.asarray(times_s, dtype=float)
        s, r = (int(i)-1 for i in link)
        tau, _ = self.geometry.at(link, t)
        return shapiro_delay(self.geometry.spacecraft[s].state(t-tau)[0],
            self.geometry.spacecraft[r].state(t)[0],
            [b.orbit.state(t-tau/2)[0] for b in self.bodies], [b.gm for b in self.bodies])

    def light_time(self, link: str, times_s):
        """TCB light time, including the emitter motion during the Shapiro delay."""
        delay = self.shapiro(link, times_s)
        t = np.asarray(times_s, dtype=float)
        s, r = (int(i)-1 for i in link)
        tau, _ = self.geometry.at(link, t)
        emitter, velocity = self.geometry.spacecraft[s].state(t-tau)
        line = self.geometry.spacecraft[r].state(t)[0]-emitter
        closing = np.sum(line*velocity, axis=-1)/(np.linalg.norm(line, axis=-1)*C_M_S)
        return tau+delay/(1-closing)

    def pseudorange(self, link: str, times_s, clocks: Sequence[ProperClock]):
        """Receiver proper time at reception minus emitter proper time at emission."""
        t = np.asarray(times_s, dtype=float)
        tau = self.light_time(link, t)
        s, r = (int(i)-1 for i in link)
        return tau+clocks[r].deviation(t)-clocks[s].deviation(t-tau)
