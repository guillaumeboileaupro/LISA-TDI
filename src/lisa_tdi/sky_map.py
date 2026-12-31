# SPDX-License-Identifier: GPL-3.0-only
"""Directional response maps and their contraction with HEALPix sky maps.

A pixel direction n points to the source; waves propagate along k = -n.
Vectors use the ephemeris axes, taken as J2000 equatorial. Maps are sampled at
pixel centres, without pixel window. The response is time-local, as in
sky_response: it is not an exact nonstationary covariance.
"""
from dataclasses import dataclass

import numpy as np

from .anisotropic_sky import GALACTIC_TO_EQUATORIAL
from .ephemeris import C_M_S, GeometricDelays
from .plane_wave import _link_geometry, _retarded_terms

ORDERINGS = ("RING","NESTED")


def _ecliptic():
    # IAU 1976 mean obliquity at J2000, 84381.448 arcseconds.
    e = np.radians(84381.448/3600)
    out = np.array([[1.,0.,0.],[0.,np.cos(e),-np.sin(e)],[0.,np.sin(e),np.cos(e)]])
    out.setflags(write=False)
    return out


# Columns are the axes of each frame in the equatorial ephemeris axes.
FRAMES = {"equatorial":np.eye(3),"galactic":GALACTIC_TO_EQUATORIAL,"ecliptic":_ecliptic()}


def _grid(nside,ordering):
    if type(nside) is not int or not 1 <= nside <= 8192:
        raise ValueError("integer nside from 1 to 8192 required")
    if ordering not in ORDERINGS:
        raise ValueError("explicit RING or NESTED ordering required")
    if ordering == "NESTED" and nside&(nside-1):
        raise ValueError("NESTED ordering needs nside to be a power of two")


def nested_to_ring(nside):
    """RING index of every NESTED pixel (Gorski et al. 2005, section 4)."""
    _grid(nside,"NESTED")
    p = np.arange(12*nside**2)
    face,inner = p//nside**2,p%nside**2
    x,y = np.zeros_like(p),np.zeros_like(p)
    for bit in range(nside.bit_length()-1):
        x |= (inner>>(2*bit)&1)<<bit
        y |= (inner>>(2*bit+1)&1)<<bit
    ring = (face//4+2)*nside-x-y-1
    column = np.array([1,3,5,7,0,2,4,6,1,3,5,7])[face]
    north,south = ring < nside,ring > 3*nside
    size = np.where(north,ring,np.where(south,4*nside-ring,nside))
    shift = np.where(north|south,0,(ring-nside)&1)
    before = np.where(north,2*size*(size-1),np.where(south,12*nside**2-2*size*(size+1),
        2*nside*(nside-1)+(ring-nside)*4*nside))
    return before+((column*size+x-y+1+shift)//2-1)%(4*size)


def healpix_directions(nside,ordering):
    """(12 nside^2, 3) unit vectors to pixel centres, in the map's own frame."""
    _grid(nside,ordering)
    count,cap = 12*nside**2,2*nside*(nside-1)
    p = np.arange(count)
    z,phi = np.empty(count),np.empty(count)
    # Northern cap; the southern one mirrors it with reversed azimuth order.
    q = p[:cap]
    ring = (1+np.floor(np.sqrt(1.+2*q)).astype(int))//2
    azimuth = (q-2*ring*(ring-1)+.5)*np.pi/(2*ring)
    rho = np.empty(count)
    gap = ring**2/(3*nside**2)
    z[:cap],phi[:cap],rho[:cap] = 1-gap,azimuth,np.sqrt(gap*(2-gap))
    z[count-cap:],phi[count-cap:],rho[count-cap:] = -z[:cap][::-1],2*np.pi-azimuth[::-1],rho[:cap][::-1]
    q = p[cap:count-cap]-cap
    ring = q//(4*nside)+nside
    z[cap:count-cap] = (4*nside-2*ring)/(3*nside)
    phi[cap:count-cap] = (q%(4*nside)+.5*(1-(ring-nside)%2))*np.pi/(2*nside)
    rho[cap:count-cap] = np.sqrt(1-z[cap:count-cap]**2)
    out = np.column_stack((rho*np.cos(phi),rho*np.sin(phi),z))
    return out[nested_to_ring(nside)] if ordering == "NESTED" else out


@dataclass(frozen=True,eq=False)
class HealpixMap:
    """Strain intensity per steradian, with explicit frame and ordering.

    intensity is the one-sided strain PSD per steradian summed over both
    polarizations, up to a common spectral factor. Any real map is accepted,
    also a signed multipole. q, u and v are optional Stokes maps in the same
    unit, with the bases of polarization_bases in the frame of the map.
    """
    intensity: np.ndarray
    ordering: str
    frame: str
    q: np.ndarray | None = None
    u: np.ndarray | None = None
    v: np.ndarray | None = None

    def __post_init__(self):
        shape = np.shape(self.intensity)
        if len(shape) != 1 or not shape[0] or shape[0]%12:
            raise ValueError("map of 12 nside^2 pixels required")
        nside = round((shape[0]/12)**.5)
        if 12*nside**2 != shape[0]:
            raise ValueError("map of 12 nside^2 pixels required")
        _grid(nside,self.ordering)
        if self.frame not in FRAMES:
            raise ValueError(f"explicit frame required, one of {tuple(FRAMES)}")
        for name in ("intensity","q","u","v"):
            raw = getattr(self,name)
            if raw is None and name != "intensity":
                continue
            m = np.array(raw,copy=True)
            if m.shape != shape or m.dtype.kind not in "fiu" or not np.isfinite(m).all():
                raise ValueError("finite real maps of equal size required")
            m = m.astype(float)
            m.setflags(write=False)
            object.__setattr__(self,name,m)

    @property
    def nside(self):
        return round((len(self.intensity)/12)**.5)

    @property
    def directions(self):
        """Source directions in the equatorial ephemeris axes."""
        return healpix_directions(self.nside,self.ordering)@FRAMES[self.frame].T


def polarization_bases(directions,frame="equatorial"):
    """(k, u, v) for source directions: u points east in the given frame.

    v = k x u then points south. e_plus = uu-vv and e_cross = uv+vu, so Q has
    the opposite sign of maps using south-south minus east-east.
    Directions are in the ephemeris axes. Poles of the frame are refused.
    """
    n = np.asarray(directions)
    if (n.ndim != 2 or n.shape[1:] != (3,) or not len(n) or n.dtype.kind != "f" or not np.isfinite(n).all()
            or not np.allclose(np.sum(n*n,axis=1),1,rtol=0,atol=1e-12)):
        raise ValueError("unit source directions required")
    if frame not in FRAMES:
        raise ValueError(f"explicit frame required, one of {tuple(FRAMES)}")
    u = np.cross(FRAMES[frame][:,2],n)
    size = np.linalg.norm(u,axis=1)
    if np.any(size < 1e-10):
        raise ValueError("polarization basis undefined at a pole")
    u /= size[:,None]
    return -n,u,np.cross(-n,u)


def directional_response(times_s,frequencies_hz,directions,*,geometry,generation,frame="equatorial"):
    """Amplitudes F[time, frequency, direction, XYZ, (plus, cross)].

    Fractional frequency per strain, for exp(2 pi i f t) waves whose phase is
    referred to spacecraft 1 at each epoch. That phase cancels in F F^H.
    """
    if any(np.iscomplexobj(a) for a in (times_s,frequencies_hz)):
        raise ValueError("real epoch and frequency grids required")
    t,f = np.asarray(times_s,dtype=float),np.asarray(frequencies_hz,dtype=float)
    if (t.ndim != 1 or f.ndim != 1 or not t.size or not f.size or not np.isfinite(t).all()
            or not np.isfinite(f).all() or np.any(f < 0) or not isinstance(geometry,GeometricDelays)):
        raise ValueError("invalid directional response inputs")
    k,u,v = polarization_bases(directions,frame)
    out = np.zeros((len(t),len(f),len(k),3,2),complex)
    for ti,epoch in enumerate(t):
        at = np.array([epoch])
        origin = geometry.spacecraft[0].state(at)[0][0]
        for i,sign,q,offset,tau,jac,link in _retarded_terms(at,geometry,generation):
            r,n = _link_geometry(q,geometry,link,tau)
            nu,nv = u@n[0],v@n[0]
            # Light time times 1 - k.n, stable for nearly parallel rays.
            delta = tau[0]*np.sum((k-n[0])**2,axis=1)/2
            phase = offset[0]+k@(r[0]-origin)/C_M_S+delta/2
            factor = -1j*np.pi*f[:,None]*sign*jac[0]*tau[0]*np.sinc(f[:,None]*delta)*np.exp(
                -2j*np.pi*f[:,None]*phase)
            out[ti,:,:,i,0] += factor*(nu**2-nv**2)
            out[ti,:,:,i,1] += factor*2*nu*nv
    if not np.isfinite(out).all():
        raise ValueError("directional response outside floating-point range")
    return out


def sky_map_response(times_s,frequencies_hz,sky,*,geometry,generation,chunk=4096):
    """R[time, frequency, i, j] = integral of F P F^H over the sky, XYZ.

    P = [[I+Q, U-iV], [U+iV, I-Q]]/2 is the polarization matrix of the map. An
    isotropic map 1/(4 pi) gives isotropic_xyz_response. A map in units of
    strain PSD per steradian gives the XYZ spectral density.
    """
    if not isinstance(sky,HealpixMap):
        raise ValueError("explicit HealpixMap required")
    if type(chunk) is not int or chunk < 1:
        raise ValueError("positive chunk required")
    n = sky.directions
    zero = np.zeros(len(n))
    q,u,v = (zero if m is None else m for m in (sky.q,sky.u,sky.v))
    p = np.array([[sky.intensity+q,u-1j*v],[u+1j*v,sky.intensity-q]])/2
    out = 0.
    for i in range(0,len(n),chunk):
        s = slice(i,i+chunk)
        a = directional_response(times_s,frequencies_hz,n[s],geometry=geometry,generation=generation,frame=sky.frame)
        out = out+np.einsum("tfdip,pqd,tfdjq->tfij",a,p[:,:,s],a.conj(),optimize=True)
    return out*4*np.pi/len(n)
