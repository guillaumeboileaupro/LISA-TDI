# SPDX-License-Identifier: GPL-3.0-only
"""Beatnote frequencies of locked lasers along the orbit.

A locked laser keeps its locking beatnote at a planned frequency. Every other
beatnote then follows from the plan and the Doppler shifts. Signs follow
LISA-Noise and LISA Instrument: received or adjacent beam minus local beam.
Offsets are relative to one nominal optical frequency.
"""
from dataclasses import dataclass

import numpy as np

from .retarded import TabulatedDelays
from .spectral_secondary import (_MOSAS, BeatnoteDrift, LaserLocking, SidebandCalibration, _adjacent)


@dataclass(frozen=True)
class FrequencyPlan:
    """Constant signed locking beatnotes, in hertz and MOSA order.

    The value of a laser on "distant" is its SCI beatnote, on "adjacent" its
    REF beatnote. A laser on a cavity defines the frequency reference and has
    no locking beatnote: its value must be 0.
    """
    locking: LaserLocking
    beatnotes_hz: tuple[float, ...]
    carrier_hz: float

    def __post_init__(self):
        if not isinstance(self.locking,LaserLocking):
            raise ValueError("expected an explicit LaserLocking")
        b = np.asarray(self.beatnotes_hz)
        if b.shape != (6,) or b.dtype.kind not in "fiu" or not np.isfinite(b).all():
            raise ValueError("six finite real locking beatnotes required")
        if any(v != 0 for v,beam in zip(b,self.locking.beams) if beam == "cavity"):
            raise ValueError("a laser on a cavity has no locking beatnote")
        if isinstance(self.carrier_hz,bool) or not np.isreal(self.carrier_hz) or not (
                np.isfinite(self.carrier_hz) and self.carrier_hz > 0.):
            raise ValueError("positive optical frequency required")
        object.__setattr__(self,"beatnotes_hz",tuple(float(v) for v in b))
        object.__setattr__(self,"carrier_hz",float(self.carrier_hz))

    def _offset(self,delays,mosa,t):
        """Laser frequency minus nominal at its own spacecraft, over nominal."""
        i = _MOSAS.index(mosa)
        beam = self.locking.beams[i]
        if beam == "cavity":
            return np.zeros_like(t)
        source = self._received(delays,mosa,t) if beam == "distant" else self._offset(delays,_adjacent(mosa),t)
        return source-self.beatnotes_hz[i]/self.carrier_hz

    def _received(self,delays,mosa,t):
        """Offset of the distant beam received on a MOSA, with Doppler shift."""
        tau,rate = delays.at(mosa[::-1],t)
        return -rate+(1-rate)*self._offset(delays,mosa[::-1],t-tau)

    def beatnotes(self,delays,times_s):
        """(laser offsets, SCI, REF) in hertz, each (time, MOSA).

        TMI beatnotes equal REF. The table must reach up to six light times
        before the first time, depending on the locking.
        """
        if not isinstance(delays,TabulatedDelays):
            raise ValueError("tabulated directed delays required")
        t = np.asarray(times_s)
        if t.ndim != 1 or t.dtype.kind not in "fiu" or not len(t) or not np.isfinite(t).all():
            raise ValueError("finite real times required")
        t = t.astype(float)
        local = np.column_stack([self._offset(delays,m,t) for m in _MOSAS])
        distant = np.column_stack([self._received(delays,m,t) for m in _MOSAS])
        adjacent = local[:,[_MOSAS.index(_adjacent(m)) for m in _MOSAS]]
        return tuple(self.carrier_hz*x for x in (local,distant-local,adjacent-local))

    def _gains(self,delays,modulation,t):
        local,sci,ref = (x/self.carrier_hz for x in self.beatnotes(delays,t))
        rate = np.column_stack([delays.at(m[::-1],t)[1] for m in _MOSAS])
        reverse = [_MOSAS.index(m[::-1]) for m in _MOSAS]
        adjacent = [_MOSAS.index(_adjacent(m)) for m in _MOSAS]
        return local,np.column_stack((sci,ref,ref,sci+(1-rate)*modulation[reverse]-modulation,
            ref+modulation[adjacent]-modulation))

    def calibration(self,delays,modulation_hz,time_s,*,drift_span_s=None,tracked=True,ranging=None):
        """SidebandCalibration with the beatnotes of one reception time.

        drift_span_s adds their linear drift, from a centred difference over
        that span; tracked follows BeatnoteDrift. The span should cover many
        delay-table steps, whose rounding limits the drift otherwise.
        """
        m = np.asarray(modulation_hz)
        if m.shape != (6,) or m.dtype.kind not in "fiu" or not np.isfinite(m).all() or m.min() <= 0:
            raise ValueError("six positive modulation frequencies required")
        m = m/self.carrier_hz
        local,gains = self._gains(delays,m,np.array([time_s],dtype=float))
        drift = None
        if drift_span_s is not None:
            if not (np.isfinite(drift_span_s) and drift_span_s > 0.):
                raise ValueError("positive drift span required")
            ends = self._gains(delays,m,time_s+np.array([-.5,.5])*drift_span_s)[1]
            drift = BeatnoteDrift(np.diff(ends,axis=0)[0]/drift_span_s,time_s,tracked)
        return SidebandCalibration(gains[0],1+local[0],m,drift=drift,ranging=ranging,locking=self.locking)
