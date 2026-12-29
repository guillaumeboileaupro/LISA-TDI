# SPDX-License-Identifier: GPL-3.0-only
"""Explicit Rust production backend; Python only prepares geometric inputs."""
import numpy as np

from .ephemeris import GeometricDelays
from .plane_wave import _link_geometry, _retarded_terms
from .sky_response import SkyQuadrature


def isotropic_xyz_response_native(times_s, frequencies_hz, *, geometry, sky,
                                  generation, workers=1):
    """Same time-local total-strain covariance as the independent reference.

    Converts path terms and sky nodes to owned primitive arrays. The native
    kernel releases the GIL, splits frequency chunks across CPU workers and
    streams angular accumulation; no Python fallback on missing extension.
    """
    from lisa_tdi_native import isotropic_covariance

    if (np.iscomplexobj(times_s) or np.iscomplexobj(frequencies_hz)
            or not isinstance(geometry,GeometricDelays) or not isinstance(sky,SkyQuadrature)
            or type(workers) is not int or not 1<=workers<=256):
        raise ValueError("invalid native response inputs")
    t,f=np.asarray(times_s,dtype=float),np.asarray(frequencies_hz,dtype=float)
    if (t.ndim!=1 or f.ndim!=1 or not t.size or not f.size
            or not np.isfinite(t).all() or not np.isfinite(f).all() or np.any(f<0)):
        raise ValueError("invalid native epoch/frequency grid")
    nodes=[(k.tolist(),u.tolist(),v.tolist(),float(w)) for k,u,v,w in
           zip(sky.k,sky.u,sky.v,sky.weights)]
    out=np.empty((len(t),len(f),3,3),complex)
    for ti,epoch in enumerate(t):
        origin=geometry.spacecraft[0].state(np.array([epoch]))[0][0]
        terms=[]
        for i,sign,q,offset,tau,jac,link in _retarded_terms(np.array([epoch]),geometry,generation):
            r,n=_link_geometry(q,geometry,link,tau)
            terms.append((i,float(sign*jac[0]),float(offset[0]),float(tau[0]),
                          (r[0]-origin).tolist(),n[0].tolist()))
        pairs=np.array(isotropic_covariance(f.tolist(),terms,nodes,workers),dtype=float)
        out[ti]=(pairs[:,0]+1j*pairs[:,1]).reshape(len(f),3,3)
    return out
