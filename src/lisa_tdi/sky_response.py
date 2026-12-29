# SPDX-License-Identifier: GPL-3.0-only
"""Time-local full directional covariance, not a stationary moving-arm PSD."""
from dataclasses import dataclass

import numpy as np

from .ephemeris import C_M_S, GeometricDelays
from .plane_wave import _link_geometry, _retarded_terms


@dataclass(frozen=True)
class SkyQuadrature:
    """Propagation vectors and right-handed transverse bases, weights in sr."""
    k: np.ndarray
    u: np.ndarray
    v: np.ndarray
    weights: np.ndarray

    def __post_init__(self):
        raw = (self.k, self.u, self.v, self.weights)
        if any(np.iscomplexobj(a) for a in raw):
            raise ValueError("real quadrature required")
        k, u, v, w = (np.array(a, dtype=float, copy=True) for a in raw)
        if (k.ndim != 2 or k.shape[1] != 3 or len(k) == 0
                or u.shape != k.shape or v.shape != k.shape or w.shape != (len(k),)
                or not all(np.isfinite(a).all() for a in (k,u,v,w))
                or np.any(w <= 0) or not np.isclose(w.sum(), 4*np.pi, rtol=0, atol=1e-12)):
            raise ValueError("invalid solid-angle quadrature")
        frame = np.stack((u,v,k), axis=1)
        if (not np.allclose(frame@frame.swapaxes(1,2), np.eye(3), rtol=0, atol=1e-12)
                or not np.allclose(np.cross(u,v), k, rtol=0, atol=1e-12)):
            raise ValueError("right-handed orthonormal sky frames required")
        for name, a in zip(("k","u","v","weights"), (k,u,v,w)):
            a.setflags(write=False)
            object.__setattr__(self, name, a)


def gauss_legendre_sky(n_mu: int, n_phi: int) -> SkyQuadrature:
    """Tensor-product quadrature on mu=cos(theta), uniform azimuth."""
    if (type(n_mu) is not int or type(n_phi) is not int or n_mu < 2 or n_phi < 3):
        raise ValueError("need at least two mu nodes and three azimuths")
    mu, w = np.polynomial.legendre.leggauss(n_mu)
    mu = np.repeat(mu,n_phi)
    phi = np.tile(2*np.pi*np.arange(n_phi)/n_phi,n_mu)
    rho = np.sqrt(1-mu**2)
    k = np.column_stack((rho*np.cos(phi),rho*np.sin(phi),mu))
    u = np.column_stack((-np.sin(phi),np.cos(phi),np.zeros_like(phi)))
    return SkyQuadrature(k,u,np.cross(k,u),np.repeat(w,n_phi)*2*np.pi/n_phi)


def isotropic_xyz_response(times_s, frequencies_hz, *, geometry, sky, generation,
                           frequency_chunk=16, sky_chunk=256):
    r"""Return R[t,f,i,j] = integral sum_p F_i^p F_j^{p*} dOmega/(8*pi).

    S_xyz = R S_h, where S_h is total one-sided strain PSD summed over
    the two polarizations and sky, isotropic and unpolarized. The result
    is a time-local response to plane waves, not an exact nonstationary
    Fourier-domain covariance. Output units (fractional frequency/strain)^2.
    """
    if any(np.iscomplexobj(a) for a in (times_s,frequencies_hz)):
        raise ValueError("real epoch and frequency grids required")
    t, f = np.asarray(times_s,dtype=float), np.asarray(frequencies_hz,dtype=float)
    if (t.ndim != 1 or f.ndim != 1 or t.size == 0 or f.size == 0
            or not np.isfinite(t).all() or not np.isfinite(f).all() or np.any(f < 0)
            or not isinstance(geometry,GeometricDelays) or not isinstance(sky,SkyQuadrature)
            or type(frequency_chunk) is not int or frequency_chunk < 1
            or type(sky_chunk) is not int or sky_chunk < 1):
        raise ValueError("invalid sky response inputs")
    out = np.zeros((len(t),len(f),3,3),complex)
    for ti, epoch in enumerate(t):
        # Remove a common sky-dependent phase, which cancels in F F^H.
        origin = geometry.spacecraft[0].state(np.array([epoch]))[0][0]
        terms = []
        for i, sign, q, offset, tau, jac, link in _retarded_terms(
                np.array([epoch]),geometry,generation):
            r, n = _link_geometry(q,geometry,link,tau)
            terms.append((i,sign*jac[0],offset[0],tau[0],(r[0]-origin)/C_M_S,n[0]))
        for si in range(0,len(sky.k),sky_chunk):
            sl = slice(si,si+sky_chunk)
            k,u,v,w = sky.k[sl],sky.u[sl],sky.v[sl],sky.weights[sl]
            projected = []
            for i,sign,offset,tau,r,n in terms:
                nu,nv = u@n,v@n
                pattern = np.column_stack((nu**2-nv**2,2*nu*nv))
                delta = tau*np.sum((k-n)**2,axis=1)/2
                projected.append((i,sign*tau,offset+k@r+delta/2,delta,pattern))
            for fi in range(0,len(f),frequency_chunk):
                fs = slice(fi,fi+frequency_chunk)
                freq = f[fs,None]
                resp = np.zeros((len(freq),len(k),3,2),complex)
                for i,amp,phase,delta,pattern in projected:
                    factor = -1j*np.pi*freq*amp*np.sinc(freq*delta)*np.exp(-2j*np.pi*freq*phase)
                    resp[:,:,i,:] += factor[:,:,None]*pattern
                out[ti,fs] += np.einsum("fdip,fdjp,d->fij",resp,resp.conj(),w,
                                         optimize=True)/(8*np.pi)
    if not np.isfinite(out).all():
        raise ValueError("sky response outside floating-point range")
    return out
