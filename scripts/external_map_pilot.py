# SPDX-License-Identifier: GPL-3.0-only
"""Directional AET covariance maps against lisagwresponse and PyTDI.

Denser than external_response_pilot.py in direction, frequency and epoch, with
frequencies on and next to the TDI transfer zeros, and waves nearly parallel to
each link. Both sides share the same spacecraft positions and light times, so
this tests the response and the delay chains, not the orbits.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import resource
import time

import numpy as np
from pytdi import michelson

from lisa_tdi.channel_basis import xyz_to_aet_matrix
from lisa_tdi.optical_links import LINKS
from lisa_tdi.plane_wave import PolarizationFrame, _link_geometry, link_response
from lisa_tdi.sky_map import directional_response, healpix_directions
from directional_response_pilot import model_from_directory
from external_response_pilot import Harmonic
from moving_arm_laser_pilot import EPOCH, HASHES
from sky_map_pilot import harmonics

NSIDE = 4
DAYS = (0,61,122,183,244,305)
SMOOTH_HZ = tuple(np.geomspace(1e-4,.1,16))
# Multiples of 1/(4 light times), where TDI-1 or TDI-2 vanish, and beside them.
ZEROS = (1,2,3)
BESIDE = (-1e-2,-1e-4,0.,1e-4,1e-2)
CADENCE,SAMPLES,OUTPUT = .5,240,210
COLLINEAR_RAD = (0.,1e-6,1e-5,1e-4,1e-3,1e-2,.1)
COLLINEAR_HZ = (1e-3,1e-2,.05)
GENERATIONS = {1:(michelson.X1_ETA,michelson.Y1_ETA,michelson.Z1_ETA),
    2:(michelson.X2_ETA,michelson.Y2_ETA,michelson.Z2_ETA)}
RECEIVER_FIRST = np.array([int(link[::-1]) for link in LINKS])


def remembered(function):
    """Same values, evaluated once per distinct time array."""
    known = {}

    def call(t):
        t = np.asarray(t,dtype=float)
        key = (t.shape,t.tobytes())
        if key not in known:
            known[key] = function(t)
        return known[key]
    return call


class External:
    """lisagwresponse links and PyTDI combinations around one epoch."""

    def __init__(self,model,epoch):
        self.t = (np.arange(SAMPLES)-OUTPUT)*CADENCE
        self.x = [{i+1:remembered(lambda q,i=i,j=j:model.spacecraft[i].state(q+epoch)[0][...,j])
                   for i in range(3)} for j in range(3)]
        self.ltt = {int(l[::-1]):remembered(lambda q,l=l:model.at(l,q+epoch)[0]) for l in LINKS}
        delay,rate = {},{}
        for l in LINKS:
            delay[f"d_{l[::-1]}"],rate[f"d_{l[::-1]}"] = model.at(l,self.t+epoch)
        self.combinations = {g:[c.build(delay,1/CADENCE,delay_derivatives=rate,order=7) for c in cs]
            for g,cs in GENERATIONS.items()}
        self.operator = {g:self._operator(g) for g in GENERATIONS}

    def tdi(self,g,y):
        measurements = {f"eta_{l[::-1]}":y[:,i] for i,l in enumerate(LINKS)}
        return np.array([c(measurements,order=15,unit="frequency")[OUTPUT] for c in self.combinations[g]])

    def _operator(self,g):
        """PyTDI output at one sample is linear in the link samples: (XYZ, sample, link)."""
        w = np.zeros((3,SAMPLES,6))
        for i in range(6):
            for s in range(SAMPLES):
                y = np.zeros((SAMPLES,6))
                y[s,i] = 1.
                w[:,s,i] = self.tdi(g,y)
        assert not w[:,:20].any() and not w[:,-10:].any()
        return w

    def links(self,source,f):
        """Complex link series for unit plus and cross waves, (time, link, polarization)."""
        source.frequency = f
        out = np.zeros((SAMPLES,6,2),complex)
        for p in (0,1):
            for amplitude,part in ((1.,1.),(-1j,1j)):
                source.amplitudes = np.zeros(2,complex)
                source.amplitudes[p] = amplitude
                out[:,:,p] += part*source.compute_gw_response(self.t,RECEIVER_FIRST)
        return out

    def source(self,n):
        return Harmonic(np.arctan2(n[1],n[0]),np.arctan2(n[2],np.hypot(n[0],n[1])),x=self.x[0],y=self.x[1],
            z=self.x[2],ltt=self.ltt,shift_sun="never",orbits="unused")


def covariance(a):
    return np.einsum("...ip,...jp->...ij",a,a.conj())/2


def epoch_maps(model,day,basis):
    epoch = 86400.*day
    external = External(model,epoch)
    arm = np.mean([model.at(l,np.array([epoch]))[0][0] for l in LINKS])
    zeros = [(n,d,n*(1+d)/(4*arm)) for n in ZEROS for d in BESIDE]
    f = np.array(SMOOTH_HZ+tuple(z[2] for z in zeros))
    n = healpix_directions(NSIDE,"RING")
    links = np.empty((len(n),len(f),SAMPLES,6,2),complex)
    for i,direction in enumerate(n):
        source = external.source(direction)
        for k,frequency in enumerate(f):
            links[i,k] = external.links(source,frequency)
    y,_ = harmonics(n)
    out = {}
    for g in GENERATIONS:
        theirs = np.einsum("cx,xsl,dfslp->fdcp",basis,external.operator[g],links,optimize=True)
        check = np.einsum("cx,xp->cp",basis,np.column_stack([external.tdi(g,links[5,3,:,:,p]) for p in (0,1)]))
        assert np.max(abs(check-theirs[3,5])) < 1e-12*np.max(abs(check))
        ours = np.einsum("cx,fdxp->fdcp",basis,directional_response([epoch],f,n,geometry=model,generation=g)[0])
        a,b = covariance(ours),covariance(theirs)
        # Scale of each direction, of each channel over the sky, and of the sky.
        largest = np.einsum("fdii->fdi",b).real.max(axis=2)
        auto = np.einsum("fdii->fi",b).real/len(n)
        pair = np.sqrt(auto[:,:,None]*auto[:,None])
        sa,sb = (np.einsum("ld,fdij->flij",y,m)/len(n) for m in (a,b))
        out[g] = dict(
            direction_error=(abs(a-b).max(axis=(2,3))/largest).max(axis=1).tolist(),
            channel_error=[(abs(a-b).max(axis=1)/pair)[k].tolist() for k in range(len(f))],
            absolute_error=abs(a-b).max(axis=(1,2,3)).tolist(),
            mean_auto=auto.tolist(),
            multipole_error=(abs(sa-sb).max(axis=(1,2,3))/auto.max(axis=1)).tolist())
    return external,dict(day=day,frequencies_hz=f.tolist(),zero_offsets=[z[:2] for z in zeros],generations=out)


def collinear(model,day,external):
    """Waves close to the direction of each link, both ways."""
    epoch = 86400.*day
    now = np.array([epoch])
    worst = {}
    for angle in COLLINEAR_RAD:
        errors,size = [],[]
        for link in LINKS:
            tau,_ = model.at(link,now)
            direction = _link_geometry(now,model,link,tau)[1][0]
            side = np.cross(direction,[0.,0.,1.])
            side /= np.linalg.norm(side)
            for sign in (1.,-1.):
                k = sign*direction*np.cos(angle)+side*np.sin(angle)
                source = external.source(-k)
                frame = PolarizationFrame(source.u,source.v,source.k)
                for f in COLLINEAR_HZ:
                    with np.errstate(all="ignore"):
                        theirs = external.links(source,f)[OUTPUT]
                    ours = link_response(now,f,geometry=model,frame=frame)[0]*np.exp(-2j*np.pi*f*epoch)
                    j = LINKS.index(link)
                    assert np.isfinite(ours).all()
                    scale = np.linalg.norm(ours)
                    size.append(float(np.linalg.norm(ours[j])/scale))
                    errors.append(float(np.linalg.norm(ours[j]-theirs[j])/scale) if np.isfinite(theirs[j]).all() else None)
        valid = [e for e in errors if e is not None]
        worst[f"{angle:g}"] = dict(largest_error=max(valid) if valid else None,external_undefined=errors.count(None),
            cases=len(errors),largest_link_response=max(size))
    return worst


def run(directory,days=DAYS):
    started = time.perf_counter()
    model = model_from_directory(directory)
    basis = xyz_to_aet_matrix()
    epochs = []
    for day in days:
        external,record = epoch_maps(model,day,basis)
        record["collinear"] = collinear(model,day,external)
        epochs.append(record)
    zero_start = len(SMOOTH_HZ)

    def worst(name,part):
        return max(np.max(np.array(e["generations"][g][name])[part]) for e in epochs for g in GENERATIONS)
    summary = {label:{name:float(worst(name,part)) for name in
        ("direction_error","channel_error","absolute_error","multipole_error")}
        for label,part in (("smooth grid",slice(0,zero_start)),("transfer zeros",slice(zero_start,None)))}
    # Rounding near an exact null sets the direction limit, the weak T channel
    # at low frequency the channel limit.
    for errors in summary.values():
        assert errors["direction_error"] < 1e-7 and errors["channel_error"] < 1e-5
        assert errors["multipole_error"] < 1e-8
    parallel = [c for e in epochs for c in e["collinear"].values()]
    assert max(c["largest_error"] for c in parallel) < 1e-10
    return dict(model="TDI-1 and TDI-2 AET covariance per direction, lisagwresponse and PyTDI, ESA CReMA 2.0",
        limitations="shared orbits and light times, leading-order response",
        versions={p:version(p) for p in ("lisagwresponse","pytdi","numpy")},source_sha256=list(HASHES),
        epoch_tcb=EPOCH,nside=NSIDE,directions=12*NSIDE**2,
        comparisons=len(days)*12*NSIDE**2*len(epochs[0]["frequencies_hz"])*len(GENERATIONS),
        summary=summary,epochs=epochs,elapsed_s=time.perf_counter()-started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    parser.add_argument("--days",type=int,nargs="+",default=DAYS)
    args = parser.parse_args()
    print(json.dumps(run(args.orbit_directory,args.days),allow_nan=False))
