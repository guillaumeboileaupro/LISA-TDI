# SPDX-License-Identifier: GPL-3.0-only
"""Explicit Rust production backend; Python only prepares geometric inputs."""
import numpy as np

from .ephemeris import GeometricDelays
from .native_broadband import NativeGeometry
from .plane_wave import _link_geometry, _retarded_terms
from .sky_map import HealpixMap, polarization_bases
from .sky_response import SkyQuadrature


def _grids(times_s,frequencies_hz):
    t,f=np.asarray(times_s,dtype=float),np.asarray(frequencies_hz,dtype=float)
    if (t.ndim!=1 or f.ndim!=1 or not t.size or not f.size
            or not np.isfinite(t).all() or not np.isfinite(f).all() or np.any(f<0)):
        raise ValueError("invalid native epoch/frequency grid")
    return t,f


def _terms(epoch,geometry,generation):
    """Retarded paths, with positions relative to spacecraft 1 at the epoch."""
    if isinstance(geometry,NativeGeometry):
        if type(generation) is not int or generation not in (1,2):
            raise ValueError("generation must be 1 or 2")
        return geometry._native.sky_terms(float(epoch),generation)
    origin=geometry.spacecraft[0].state(np.array([epoch]))[0][0]
    terms=[]
    for i,sign,q,offset,tau,jac,link in _retarded_terms(np.array([epoch]),geometry,generation):
        r,n=_link_geometry(q,geometry,link,tau)
        terms.append((i,float(sign*jac[0]),float(offset[0]),float(tau[0]),
                      (r[0]-origin).tolist(),n[0].tolist()))
    return terms


def isotropic_xyz_response_native(times_s, frequencies_hz, *, geometry, sky,
                                  generation, workers=1):
    """Same time-local total-strain covariance as the independent reference.

    geometry may be a NativeGeometry: paths are then solved in Rust, which
    matters for small skies and many epochs.

    Converts path terms and sky nodes to owned primitive arrays. The native
    kernel releases the GIL, splits frequency chunks across CPU workers and
    streams angular accumulation; no Python fallback on missing extension.
    """
    from lisa_tdi_native import isotropic_covariance

    if (np.iscomplexobj(times_s) or np.iscomplexobj(frequencies_hz)
            or not isinstance(geometry,(GeometricDelays,NativeGeometry)) or not isinstance(sky,SkyQuadrature)
            or type(workers) is not int or not 1<=workers<=256):
        raise ValueError("invalid native response inputs")
    t,f=_grids(times_s,frequencies_hz)
    nodes=[(k.tolist(),u.tolist(),v.tolist(),float(w)) for k,u,v,w in
           zip(sky.k,sky.u,sky.v,sky.weights)]
    out=np.empty((len(t),len(f),3,3),complex)
    for ti,epoch in enumerate(t):
        terms=_terms(epoch,geometry,generation)
        pairs=np.array(isotropic_covariance(f.tolist(),terms,nodes,workers),dtype=float)
        out[ti]=(pairs[:,0]+1j*pairs[:,1]).reshape(len(f),3,3)
    return out


def sky_map_response_native(times_s,frequencies_hz,maps,*,geometry,generation,workers=1):
    """R[map, time, frequency, i, j], the native form of sky_map_response.

    maps is a sequence of HealpixMap sharing nside, ordering and frame. Their
    directions are evaluated once, so many maps cost little more than one.
    """
    from lisa_tdi_native import sky_maps_covariance

    maps=tuple(maps)
    if (np.iscomplexobj(times_s) or np.iscomplexobj(frequencies_hz)
            or not isinstance(geometry,(GeometricDelays,NativeGeometry)) or not maps or not all(isinstance(m,HealpixMap) for m in maps)
            or len({(m.nside,m.ordering,m.frame) for m in maps})!=1
            or type(workers) is not int or not 1<=workers<=256):
        raise ValueError("invalid native sky map inputs")
    t,f=_grids(times_s,frequencies_hz)
    n=maps[0].directions
    k,u,v=polarization_bases(n,maps[0].frame)
    nodes=np.column_stack((k,u,v,np.full(len(n),4*np.pi/len(n)))).astype("<f8").tobytes()
    zero=np.zeros(len(n))
    stokes=np.array([np.column_stack([zero if s is None else s for s in (m.intensity,m.q,m.u,m.v)])
                     for m in maps]).astype("<f8").tobytes()
    out=np.empty((len(maps),len(t),len(f),3,3),complex)
    for ti,epoch in enumerate(t):
        raw=sky_maps_covariance(f.tolist(),_terms(epoch,geometry,generation),nodes,stokes,workers)
        out[:,ti]=np.frombuffer(raw,dtype="<c16").reshape(len(f),len(maps),3,3).swapaxes(0,1)
    return out
