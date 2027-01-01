# SPDX-License-Identifier: GPL-3.0-only
"""Rust form of relativistic.py, with light-time rates and tables for TDI.

Times are TCB reception times; states are barycentric, or heliocentric with the
Sun at rest, in the same frame for spacecraft and bodies.
"""
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .native_broadband import NativeGeometry, _real, _times
from .retarded import TabulatedDelays


@dataclass(frozen=True)
class LightTimes:
    """Arrays (time, link), in LINKS order; rate is d(light time)/d(TCB)."""
    shapiro_s: np.ndarray
    light_time_s: np.ndarray
    rate: np.ndarray


class NativeRelativisticDelays:
    """Light times and pseudoranges of a NativeGeometry and point masses.

    bodies: (GM in m^3/s^2, (times, positions, velocities)) for each mass.
    """
    def __init__(self, geometry: NativeGeometry, bodies: Sequence):
        if not isinstance(geometry, NativeGeometry):
            raise ValueError("NativeGeometry required")
        packed = []
        for gm,(t,p,v) in bodies:
            t,p,v = _times(t),_real(p),_real(v)
            if not np.isfinite(gm) or gm <= 0 or p.shape != (len(t),3) or v.shape != p.shape:
                raise ValueError("positive GM and matching state arrays required")
            packed.append((float(gm),(t.tolist(),p.tolist(),v.tolist())))
        if not packed:
            raise ValueError("at least one body required")
        from lisa_tdi_native import NativeBodies
        self._geometry,self._bodies = geometry._native,NativeBodies(packed)

    def light_times(self, times_s, *, workers=1) -> LightTimes:
        t = np.ascontiguousarray(_times(times_s))
        out = np.empty((len(t),18))
        self._bodies.light_times(self._geometry,t,out,workers)
        return LightTimes(out[:,:6],out[:,6:12],out[:,12:])

    def tabulate(self, times_s, *, workers=1) -> TabulatedDelays:
        """Delays for the sampled and spectral TDI kernels, in TCB."""
        x = self.light_times(times_s,workers=workers)
        return TabulatedDelays(_times(times_s),x.light_time_s,x.rate)

    def clocks(self, *, zero_s, start_s, stop_s, panel_s=86400.):
        """Three proper clocks, equal to TCB at zero_s, valid on [start, stop]."""
        return self._bodies.clocks(self._geometry,float(zero_s),float(start_s),float(stop_s),float(panel_s))

    def pseudoranges(self, times_s, clocks, *, workers=1):
        """Six pseudoranges (time, link) and three proper-TCB (time, spacecraft)."""
        t = np.ascontiguousarray(_times(times_s))
        out = np.empty((len(t),9))
        self._bodies.pseudoranges(self._geometry,clocks,t,out,workers)
        return out[:,:6],out[:,6:]
