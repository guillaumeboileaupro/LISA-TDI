# SPDX-License-Identifier: GPL-3.0-only
"""Multipole response and HEALPix resolution, ESA CReMA orbits, TDI-2 AET.

Response to each spherical harmonic of an unpolarized sky, by HEALPix sums
compared with a finer Gauss-Legendre reference. The Galactic frame fixes the
harmonics. The maps are synthetic: no source population enters.
"""
import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
from lisa_tdi.channel_basis import xyz_to_aet_matrix
from lisa_tdi.native_sky import sky_map_response_native
from lisa_tdi.sky_map import FRAMES, HealpixMap, directional_response, healpix_directions, sky_map_response
from lisa_tdi.sky_response import gauss_legendre_sky
from directional_response_pilot import model_from_directory

DAYS = (0,91,182,273)
FREQUENCIES_HZ = np.array([1e-4,1e-3,3e-3,1e-2,2e-2,5e-2,1e-1])
NSIDES = (4,8,16,32)
DEGREES = 6
REFERENCE = (40,80)
FRAME = "galactic"


def harmonics(n):
    """Real spherical harmonics up to DEGREES with unit mean square, (lm, n).

    Stable recurrence on normalized associated Legendre functions.
    """
    z,phi = n[:,2],np.arctan2(n[:,1],n[:,0])
    rho = np.hypot(n[:,0],n[:,1])
    p = {}
    for m in range(DEGREES+1):
        p[m,m] = np.ones_like(z) if m == 0 else p[m-1,m-1]*rho*np.sqrt((2*m+1)/(2*m))
        for l in range(m+1,DEGREES+1):
            a = np.sqrt((4*l*l-1)/(l*l-m*m))
            b = np.sqrt(((l-1)**2-m*m)/(4*(l-1)**2-1)) if l-1 > m else 0.
            p[l,m] = a*(z*p[l-1,m]-(b*p[l-2,m] if b else 0.))
    out,degree = [],[]
    for l in range(DEGREES+1):
        for m in range(-l,l+1):
            trig = np.cos(m*phi) if m >= 0 else np.sin(-m*phi)
            out.append(p[l,abs(m)]*trig*(np.sqrt(2) if m else 1.))
            degree.append(l)
    return np.array(out),np.array(degree)


def multipoles(model,day,n,weights):
    """AET response to each harmonic, (frequency, lm, i, j), mean over sky."""
    basis = xyz_to_aet_matrix()
    y,degree = harmonics(n)
    a = directional_response([86400.*day],FREQUENCIES_HZ,n@FRAMES[FRAME].T,geometry=model,generation=2,frame=FRAME)[0]
    a = np.einsum("ic,fdcp->fdip",basis,a)
    power = np.einsum("fdip,fdjp->fdij",a,a.conj())/2
    return np.einsum("ld,d,fdij->flij",y,weights,power,optimize=True),degree


def native_check(model):
    """All harmonics at nside 16 through the native kernel, against Python."""
    n = healpix_directions(16,"RING")
    maps = [HealpixMap(y/(4*np.pi),"RING",FRAME) for y in harmonics(n)[0]]
    options = dict(geometry=model,generation=2)
    seconds,results = {},[]
    for workers in (1,4):
        begun = time.perf_counter()
        results.append(sky_map_response_native([0.],FREQUENCIES_HZ,maps,workers=workers,**options))
        seconds[f"native_{workers}_workers"] = time.perf_counter()-begun
    np.testing.assert_array_equal(*results)
    begun = time.perf_counter()
    reference = np.array([sky_map_response([0.],FREQUENCIES_HZ,m,**options) for m in maps])
    seconds["python"] = time.perf_counter()-begun
    scale = abs(reference[0]).max(axis=(-2,-1))
    error = float(np.max(abs(results[0]-reference)/scale[None,...,None,None]))
    assert error < 2e-9
    return dict(maps=len(maps),relative_difference=error,seconds=seconds)


def run(directory):
    started = time.perf_counter()
    model = model_from_directory(directory)
    fine = gauss_legendre_sky(*REFERENCE)
    n = -fine.k
    y,degree = harmonics(n)
    gram = y*(fine.weights/(4*np.pi))@y.T
    assert np.max(abs(gram-np.eye(len(y)))) < 1e-12
    epochs = []
    for day in DAYS:
        ref,_ = multipoles(model,day,n,fine.weights/(4*np.pi))
        check = gauss_legendre_sky(24,48)
        coarse,_ = multipoles(model,day,-check.k,check.weights/(4*np.pi))
        # Scale: isotropic power of the strongest pair of channels.
        iso = np.sqrt(np.einsum("fii->fi",ref[:,0]).real)
        scale = iso[:,:,None]*iso[:,None]
        largest = np.max(np.einsum("fii->fi",ref[:,0]).real,axis=1)
        error = {}
        for nside in NSIDES:
            h = healpix_directions(nside,"RING")
            got,_ = multipoles(model,day,h,np.full(len(h),1/len(h)))
            diff = abs(got-ref)
            error[str(nside)] = dict(relative_to_largest_channel=[float((diff[f]/largest[f]).max()) for f in range(len(largest))],
                isotropic_autos={c:[float(abs(got[f,0,i,i]-ref[f,0,i,i])/ref[f,0,i,i].real) for f in range(len(largest))] for i,c in enumerate("AET")})
        # Total weight of each degree in each spectrum, independent of frame.
        strength = {}
        for name,(i,j) in dict(AA=(0,0),EE=(1,1),TT=(2,2),AE=(0,1),AT=(0,2),ET=(1,2)).items():
            r = abs(ref[:,:,i,j]/scale[:,i,j][:,None])**2
            strength[name] = [[float(np.sqrt(r[f,degree == l].sum())) for l in range(DEGREES+1)] for f in range(len(largest))]
        epochs.append(dict(day=day,reference_change=float(np.max(abs(coarse-ref)/largest[:,None,None,None])),
            healpix_error=error,degree_strength=strength))
    worst = {n:np.max([e["healpix_error"][n]["relative_to_largest_channel"] for e in epochs],axis=0).tolist() for n in map(str,NSIDES)}
    autos = {n:{c:float(np.max([e["healpix_error"][n]["isotropic_autos"][c] for e in epochs])) for c in "AET"} for n in map(str,NSIDES)}
    return dict(model="time-local TDI-2 AET response to spherical harmonics, ESA CReMA 2.0",
        limitations="leading-order response, pixel centres without window, synthetic harmonics",
        frame=FRAME,frequencies_hz=FREQUENCIES_HZ.tolist(),max_degree=DEGREES,
        worst_multipole_error=worst,worst_isotropic_auto_error=autos,native=native_check(model),epochs=epochs,
        elapsed_s=time.perf_counter()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    print(json.dumps(run(parser.parse_args().orbit_directory),indent=2,allow_nan=False))
