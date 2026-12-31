# SPDX-License-Identifier: GPL-3.0-only
"""Explicit Rust geometric orbit and sampled-strain response API.

The OEM parser verifies identity, units and coordinate conventions. All
interpolation, light-cone solves, delay paths and strain evaluation are native.
"""
import numpy as np

from .broadband import StrainResponse
from .ephemeris import read_esa_oem_states
from .optical_links import LINKS
from .plane_wave import PolarizationFrame
from .retarded import TabulatedDelays
from .velocity_response import VELOCITY_PARTS, _selection


def _real(x):
    if np.iscomplexobj(x):
        raise ValueError("real coordinates required")
    return np.asarray(x, dtype=float)


def _times(x):
    a = _real(x)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all():
        raise ValueError("expected finite nonempty time vector")
    return a


class NativeGeometry:
    """Three ordered arrays of times [s], positions [m], velocities [m/s]."""
    def __init__(self, states):
        if len(states) != 3:
            raise ValueError("expected three ordered spacecraft")
        arrays=[]
        for t,p,v in states:
            t,p,v=_times(t),_real(p),_real(v)
            if p.shape!=(len(t),3) or v.shape!=p.shape:
                raise ValueError("expected matching state arrays")
            arrays.append((t.tolist(),p.tolist(),v.tolist()))
        from lisa_tdi_native import NativeConstellation
        self._native=NativeConstellation(arrays)

    @classmethod
    def from_esa_oem(cls, paths, *, epoch_tcb, expected_sha256):
        if len(paths)!=3 or len(expected_sha256)!=3:
            raise ValueError("expected three paths and three SHA-256 identities")
        return cls([read_esa_oem_states(p,epoch_tcb=epoch_tcb,expected_sha256=d)
                    for p,d in zip(paths,expected_sha256)])

    def state(self, spacecraft, times_s):
        if type(spacecraft) is not int or spacecraft not in (1,2,3):
            raise ValueError("spacecraft must be 1, 2 or 3")
        p,v=self._native.state(spacecraft-1,_times(times_s).tolist())
        return np.asarray(p),np.asarray(v)

    def at(self, link, times_s):
        if link not in LINKS:
            raise ValueError("expected sender-receiver link")
        tau,rate=self._native.delays(LINKS.index(link),_times(times_s).tolist())
        return np.asarray(tau),np.asarray(rate)

    def tabulate(self,times_s):
        t=_times(times_s)
        values=[self.at(link,t) for link in LINKS]
        return TabulatedDelays(t,np.column_stack([x[0] for x in values]),
                               np.column_stack([x[1] for x in values]))


class NativeStrain:
    """Native two-polarization uniform strain interpolation."""
    def __init__(self,values,*,start_s,cadence_s,derivatives=None):
        h=_real(values)
        m=None if derivatives is None else _real(derivatives)
        if h.ndim!=2 or h.shape[1]!=2 or (m is not None and m.shape!=h.shape):
            raise ValueError("expected two strain polarizations and matching derivatives")
        start,dt=_real(start_s),_real(cadence_s)
        if start.ndim!=0 or dt.ndim!=0:
            raise ValueError("expected scalar strain grid coordinates")
        from lisa_tdi_native import NativeSampledStrain
        self._native=NativeSampledStrain(h.tolist(),float(start),float(dt),
                                        None if m is None else m.tolist())

    def mean_derivative(self,right_s,duration_s):
        q,d=np.broadcast_arrays(_real(right_s),_real(duration_s))
        values,valid=self._native.mean_derivative(q.ravel().tolist(),d.ravel().tolist())
        return np.asarray(values).reshape(q.shape+(2,)),np.asarray(valid,dtype=bool).reshape(q.shape)


def _args(times_s,geometry,frame,strain,workers):
    if (not isinstance(geometry,NativeGeometry) or not isinstance(frame,PolarizationFrame)
            or not isinstance(strain,NativeStrain) or type(workers) is not int
            or not 1<=workers<=256):
        raise ValueError("explicit native geometry, strain, polarization frame and workers required")
    return geometry._native,_times(times_s).tolist(),frame.u.tolist(),frame.v.tolist(),frame.k.tolist()


def link_strain_response_native(times_s,*,geometry,frame,strain,workers=1):
    args=_args(times_s,geometry,frame,strain,workers)
    y,v=strain._native.links(*args,workers)
    return StrainResponse(np.asarray(y),np.asarray(v,dtype=bool),LINKS)


def xyz_strain_response_native(times_s,*,geometry,frame,strain,generation,workers=1):
    if type(generation) is not int or generation not in (1,2):
        raise ValueError("generation must be 1 or 2")
    args=_args(times_s,geometry,frame,strain,workers)
    y,v=strain._native.xyz(*args,generation,workers)
    return StrainResponse(np.asarray(y),np.asarray(v,dtype=bool),("X","Y","Z"))


def link_velocity_correction_native(times_s,*,geometry,frame,strain,parts=VELOCITY_PARTS,workers=1):
    """Native link_velocity_correction of velocity_response.py."""
    args=_args(times_s,geometry,frame,strain,workers)
    y,v=strain._native.velocity_links(*args,_selection(parts),workers)
    return StrainResponse(np.asarray(y),np.asarray(v,dtype=bool),LINKS)


def xyz_velocity_correction_native(times_s,*,geometry,frame,strain,generation,
                                   parts=VELOCITY_PARTS,workers=1):
    """Native xyz_velocity_correction of velocity_response.py."""
    if type(generation) is not int or generation not in (1,2):
        raise ValueError("generation must be 1 or 2")
    args=_args(times_s,geometry,frame,strain,workers)
    y,v=strain._native.velocity_xyz(*args,_selection(parts),generation,workers)
    return StrainResponse(np.asarray(y),np.asarray(v,dtype=bool),("X","Y","Z"))
