# SPDX-License-Identifier: GPL-3.0-only
"""Explicit Rust geometric orbit and sampled-strain response API.

The OEM parser verifies identity, units and coordinate conventions. All
interpolation, light-cone solves, delay paths and strain evaluation are native.
"""
from functools import cached_property
from types import SimpleNamespace

import numpy as np
from gw_constants import C_M_S

from .broadband import StrainResponse
from .ephemeris import read_esa_oem_states
from .optical_links import LINKS
from .plane_wave import PolarizationFrame
from .retarded import TabulatedDelays
from .velocity_response import VELOCITY_PARTS, _selection

# Largest block: response times, and strain samples read for them.
BLOCK_TIMES = 65536
BLOCK_SAMPLES = 262144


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
    """Two-polarization uniform strain, interpolated in Rust.

    values and derivatives have shape (samples, 2). They are not copied, so a
    numpy.memmap can be larger than memory: do not change them afterwards.
    Samples are checked when they are read.
    """
    def __init__(self,values,*,start_s,cadence_s,derivatives=None):
        h=_real(values)
        m=None if derivatives is None else _real(derivatives)
        if h.ndim!=2 or h.shape[1]!=2 or len(h)<3 or (m is not None and m.shape!=h.shape):
            raise ValueError("expected two strain polarizations and matching derivatives")
        start,dt=_real(start_s),_real(cadence_s)
        if start.ndim!=0 or dt.ndim!=0 or not np.isfinite(start) or not np.isfinite(dt) or dt<=0:
            raise ValueError("expected scalar strain grid coordinates")
        self._values,self._derivatives=h,m
        self.start_s,self.cadence_s=float(start),float(dt)

    @cached_property
    def _native(self):
        """The whole record in Rust, about 80 bytes per sample."""
        from lisa_tdi_native import NativeSampledStrain
        m=self._derivatives
        return NativeSampledStrain(np.ascontiguousarray(self._values),self.start_s,self.cadence_s,
                                   None if m is None else np.ascontiguousarray(m))

    def mean_derivative(self,right_s,duration_s):
        q,d=np.broadcast_arrays(_real(right_s),_real(duration_s))
        values,valid=self._native.mean_derivative(q.ravel().tolist(),d.ravel().tolist())
        return np.asarray(values).reshape(q.shape+(2,)),np.asarray(valid,dtype=bool).reshape(q.shape)


def _window(strain,geometry,frame,times,links,margin_s):
    """Samples probably needed for these times; the kernel checks them.

    links is the largest number of delays before the last evaluated link, plus
    two light times for the longest secant.
    """
    t=np.linspace(times.min(),times.max(),9)
    wave=np.array([geometry.state(i,t)[0]@frame.k for i in (1,2,3)])/C_M_S
    tau=max(geometry.at(link,t)[0].max() for link in LINKS)
    low=(t-wave.max(0)).min()-links*tau-margin_s
    high=(t-wave.min(0)).max()+margin_s
    n=len(strain._values)
    a,b=((x-strain.start_s)/strain.cadence_s for x in (low,high))
    # At least eight samples of the record, also for times outside it.
    first=int(np.clip(np.floor(a)-2,0,max(n-8,0)))
    return first,int(np.clip(np.ceil(b)+3,min(first+8,n),n))


def _response(times_s,channels,*,geometry,frame,strain,workers,generation=None,parts=None):
    """Consecutive times together, each block with the samples it needs.

    Samples keep their index in the record: blocks do not change any bit.
    """
    if (not isinstance(geometry,NativeGeometry) or not isinstance(frame,PolarizationFrame)
            or not isinstance(strain,NativeStrain) or type(workers) is not int
            or not 1<=workers<=256):
        raise ValueError("explicit native geometry, strain, polarization frame and workers required")
    from lisa_tdi_native import strain_response_block
    t=np.ascontiguousarray(_times(times_s))
    h,m=strain._values,strain._derivatives
    out=np.empty((len(t),len(channels)))
    links=2 if generation is None else 4*generation+1
    config=SimpleNamespace(start_s=strain.start_s,cadence_s=strain.cadence_s,total=len(h),
        u=frame.u.tolist(),v=frame.v.tolist(),k=frame.k.tolist(),
        generation=generation,parts=parts,workers=workers)
    first,size=0,BLOCK_TIMES
    while first<len(t):
        margin=5.
        while True:
            rows=slice(first,first+size)
            a,b=_window(strain,geometry,frame,t[rows],links,margin)
            if b-a>BLOCK_SAMPLES and size>1:
                size=(min(size,len(t)-first)+1)//2
                continue
            config.origin=a
            if strain_response_block(geometry._native,np.ascontiguousarray(h[a:b]),
                    None if m is None else np.ascontiguousarray(m[a:b]),t[rows],out[rows],config):
                break
            if (a,b)==(0,len(h)):
                raise RuntimeError("native strain response: whole record reported as incomplete")
            margin*=4
        first+=size
    return StrainResponse(out,~np.isnan(out),channels)


def _generation(value):
    if type(value) is not int or value not in (1,2):
        raise ValueError("generation must be 1 or 2")
    return value


def link_strain_response_native(times_s,*,geometry,frame,strain,workers=1):
    return _response(times_s,LINKS,geometry=geometry,frame=frame,strain=strain,workers=workers)


def xyz_strain_response_native(times_s,*,geometry,frame,strain,generation,workers=1):
    return _response(times_s,("X","Y","Z"),geometry=geometry,frame=frame,strain=strain,
                     workers=workers,generation=_generation(generation))


def link_velocity_correction_native(times_s,*,geometry,frame,strain,parts=VELOCITY_PARTS,workers=1):
    """Native link_velocity_correction of velocity_response.py."""
    return _response(times_s,LINKS,geometry=geometry,frame=frame,strain=strain,workers=workers,
                     parts=_selection(parts))


def xyz_velocity_correction_native(times_s,*,geometry,frame,strain,generation,
                                   parts=VELOCITY_PARTS,workers=1):
    """Native xyz_velocity_correction of velocity_response.py."""
    return _response(times_s,("X","Y","Z"),geometry=geometry,frame=frame,strain=strain,workers=workers,
                     generation=_generation(generation),parts=_selection(parts))
