# SPDX-License-Identifier: GPL-3.0-only
"""Retarded geometric light times from spacecraft state vectors.

The OEM reader supports the specific ESA CReMA TCB/SUN/EME2000 single
segment format. The light-cone calculation is Euclidean in the supplied
heliocentric coordinates: solar-system barycentric transformation, Shapiro
delay, clocks, proper pseudoranges and ranging errors remain out of scope.
"""
from dataclasses import dataclass
from datetime import datetime
import hashlib
from pathlib import Path

import numpy as np

from .optical_links import LINKS
from .retarded import TabulatedDelays

from gw_constants import C_M_S


class HermiteOrbit:
    """Degree-seven local Hermite interpolation using four positions/velocities.

    Each interval uses the four adjacent (position, velocity) states, with
    a centered polynomial in a dimensionless local time coordinate.
    Velocity is the derivative of the same polynomial. Inputs are in SI.
    """
    def __init__(self, times_s: np.ndarray, positions_m: np.ndarray, velocities_m_s: np.ndarray):
        t = np.array(times_s,dtype=float,copy=True)
        p = np.asarray(positions_m,dtype=float)
        v = np.asarray(velocities_m_s,dtype=float)
        if (t.ndim != 1 or len(t)<4 or p.shape != (len(t),3) or v.shape!=p.shape
                or not all(np.isfinite(a).all() for a in (t,p,v))
                or not np.all(np.diff(t)>0)):
            raise ValueError("invalid orbit state vectors")
        self.times_s = t
        self._scale = np.diff(t)
        self._anchor = p[:-1].copy()
        self._coeff = np.empty((len(t)-1,8,3))
        for i,h in enumerate(self._scale):
            k = min(max(i-1,0),len(t)-4)
            u = (t[k:k+4]-t[i])/h
            mat = np.empty((8,8))
            mat[:4] = u[:,None]**np.arange(8)
            mat[4:,0] = 0.
            mat[4:,1:] = np.arange(1,8)*u[:,None]**np.arange(7)
            rhs = np.concatenate((p[k:k+4]-p[i],h*v[k:k+4]),axis=0)
            self._coeff[i] = np.linalg.solve(mat,rhs)
        for a in (self.times_s,self._scale,self._anchor,self._coeff):
            a.setflags(write=False)

    def state(self, times_s: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
        q = np.asarray(times_s,dtype=float)
        if not np.all(np.isfinite(q)&(q>=self.times_s[0])&(q<=self.times_s[-1])):
            raise ValueError("orbital extrapolation is not allowed")
        i = np.clip(np.searchsorted(self.times_s,q,side="right")-1,0,len(self.times_s)-2)
        u = ((q-self.times_s[i])/self._scale[i])[...,None]
        c = self._coeff[i]
        p = c[...,7,:].copy()
        v = 7*c[...,7,:]
        for k in range(6,-1,-1):
            p = u*p+c[...,k,:]
            if k>=1:
                v = u*v+k*c[...,k,:]
        return self._anchor[i]+p,v/self._scale[i][...,None]


def read_esa_oem_states(path: Path, *, epoch_tcb: str, expected_sha256: str,
                        max_bytes: int = 8*1024*1024):
    """Read a checksum-pinned ESA OEM (km, km/s) in local TCB seconds.

    The third triplet (acceleration) is present in the CReMA files but is
    not needed by the specified degree-7 position/velocity Hermite model.
    The epoch is a TCB coordinate-time label, not a UTC conversion.
    """
    # Bound input before parsing: ~208 kB per spacecraft at three days, 25 MB hourly.
    with Path(path).open("rb") as stream:
        raw = stream.read(max_bytes+1)
    if len(raw)>max_bytes:
        raise ValueError("OEM exceeds bounded-reader limit; raise max_bytes explicitly")
    if hashlib.sha256(raw).hexdigest()!=expected_sha256:
        raise ValueError("OEM checksum mismatch")
    epoch = datetime.fromisoformat(epoch_tcb)
    if epoch.tzinfo is not None:
        raise ValueError("TCB epoch must be an unzoned coordinate-time label")
    lines = raw.decode("ascii").splitlines()
    if lines.count("META_START")!=1 or lines.count("META_STOP")!=1:
        raise ValueError("only a single OEM metadata segment is supported")
    start,stop = lines.index("META_START"),lines.index("META_STOP")
    meta = dict(tuple(v.strip() for v in line.split("=",1))
                for line in lines[start+1:stop] if "=" in line)
    required = {"CENTER_NAME":"SUN","REF_FRAME":"EME2000","TIME_SYSTEM":"TCB",
                "INTERPOLATION":"HERMITE","INTERPOLATION_DEGREE":"7"}
    if any(meta.get(k)!=v for k,v in required.items()):
        raise ValueError("unexpected OEM origin, time system, frame or interpolation")
    t,states = [],[]
    for line in lines[stop+1:]:
        if not line.strip() or line.lstrip().startswith("COMMENT"):
            continue
        row = line.split()
        if len(row)!=10:
            raise ValueError("unexpected OEM state-vector columns")
        stamp = datetime.fromisoformat(row[0])
        if stamp.tzinfo is not None:
            raise ValueError("unexpected time scale in state-vector row")
        t.append((stamp-epoch).total_seconds())
        states.append([float(x) for x in row[1:]])
    a = np.asarray(states,dtype=float)
    if a.ndim!=2 or a.shape[1]!=9 or not np.isfinite(a).all():
        raise ValueError("invalid state-vector data")
    return np.array(t),1000*a[:,:3],1000*a[:,3:6]


def read_esa_oem(path: Path, *, epoch_tcb: str, expected_sha256: str) -> HermiteOrbit:
    """Checksum-pinned OEM states, interpolated by the Python reference."""
    return HermiteOrbit(*read_esa_oem_states(path,epoch_tcb=epoch_tcb,
                                            expected_sha256=expected_sha256))


@dataclass(frozen=True)
class GeometricDelays:
    """Light time from a retarded emitter to a receiver at the query time."""
    spacecraft: tuple[HermiteOrbit,HermiteOrbit,HermiteOrbit]

    def __post_init__(self):
        if len(self.spacecraft)!=3 or any(not isinstance(x,HermiteOrbit) for x in self.spacecraft):
            raise ValueError("three ordered spacecraft states required")

    def at(self, link: str, times_s: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
        if link not in LINKS:
            raise ValueError("invalid sender-receiver link")
        s,r = (int(k)-1 for k in link)
        t = np.asarray(times_s,dtype=float)
        receiver,vr = self.spacecraft[r].state(t)
        emitter,_ = self.spacecraft[s].state(t)
        tau = np.linalg.norm(receiver-emitter,axis=-1)/C_M_S
        # Fixed-point contraction is O(v/c) for the spacecraft.
        for _ in range(12):
            emitter,vs = self.spacecraft[s].state(t-tau)
            difference = receiver-emitter
            distance = np.linalg.norm(difference,axis=-1)
            next_tau = distance/C_M_S
            if np.all(abs(next_tau-tau)<2e-12):
                tau = next_tau
                break
            tau = next_tau
        else:
            raise ValueError("light-cone solve did not converge")
        if not np.all(np.isfinite(distance)&(distance>0)):
            raise ValueError("invalid separation")
        # c tau = |r_r(t)-r_s(t-tau)|; differentiate implicitly.
        direction = difference/distance[...,None]
        rate = (np.sum(direction*(vr-vs),axis=-1)
                /(C_M_S-np.sum(direction*vs,axis=-1)))
        if not np.all(np.isfinite(rate)&(rate<1)):
            raise ValueError("invalid light-time derivative")
        return tau,rate

    def tabulate(self,times_s: np.ndarray) -> TabulatedDelays:
        t = np.asarray(times_s,dtype=float)
        values = [self.at(link,t) for link in LINKS]
        return TabulatedDelays(t,np.column_stack([x[0] for x in values]),
                               np.column_stack([x[1] for x in values]))
