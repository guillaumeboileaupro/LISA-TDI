# SPDX-License-Identifier: GPL-3.0-only
"""TDI on carrier measurements simulated by LISA Instrument, CReMA arms (TDI-05.3).

The simulator makes locked lasers, test-mass, backlink and readout noise, its
onboard filter and the decimation to 4 Hz. This TDI and PyTDI then process the
same samples, and the A/E/T spectra are compared with the LISA-Noise carrier
model. Clock, ranging, sideband and jitter noises are off. Levels are the
simulator defaults, not a mission calibration.
"""
import argparse
import json
from importlib.metadata import version
from pathlib import Path
import resource
import tempfile
import time

import h5py
import numpy as np
from gw_constants import C_M_S
from gw_core.contracts import SampleAxis
from gw_core.spectral_provenance import EmpiricalSampling
from lisa_noise.carrier_topology import CARRIER_PRIMITIVES, carrier_terms
from lisainstrument import Instrument
from lisainstrument.streams.numpy_store import store_bundle_numpy
from pytdi import michelson

from lisa_tdi.channel_basis import xyz_to_aet_matrix
from lisa_tdi.intermediary import MOSAS, _CYCLIC, _adjacent
from lisa_tdi.michelson import Measurement, static_michelson_transfer
from lisa_tdi.native_broadband import NativeGeometry
from lisa_tdi.native_retarded import eta_links_native, michelson_xyz_native
from lisa_tdi.optical_links import LINKS
from lisa_tdi.segment_spectra import expected_estimate, whitened
from moving_arm_laser_pilot import EPOCH, HASHES

DT = .25
DAY = 30
SEGMENT = 16384
EDGE = 400
BAND = (.002,.1)
SOURCE_BAND = (.0003,.12)
SUBBANDS = (.002,.005,.01,.02,.05,.1)
KINDS = ("sci","ref","tmi")
SECONDARY = ["test-mass","backlink","oms"]
# Simulator defaults: m/sqrt(Hz) with a knee, and m/s^2/sqrt(Hz).
DISPLACEMENT = dict(backlink=3e-12,oms_sci=6.35e-12,oms_ref=3.32e-12,oms_tmi=1.42e-12)
DISPLACEMENT_KNEE,ACCELERATION,TM_KNEE,TM_BREAK = .002,2.4e-15,.0004,.008
ROTATION = xyz_to_aet_matrix()


def write_orbits(path,table):
    """Light times and rates in the LISA Orbits layout read by the simulator."""
    order = ("12","23","31","13","32","21")
    column = [LINKS.index(m[::-1]) for m in order]
    with h5py.File(path,"w") as h5:
        t = table.times_s
        h5.attrs.update(version="2.0",t0=t[0],dt=t[1]-t[0],size=len(t))
        h5["tcb/ltt"] = table.light_times_s[:,column]
        h5["tcb/d_ltt"] = table.light_time_rates[:,column]


def simulate(path,size,seed,noises):
    sim = Instrument(size=size,dt=DT,t0=0.,seed=seed,orbits=str(path),orbit_dataset="tcb/ltt",lock="N1-12")
    sim.disable_all_noises(excluding=noises)
    streams = sim.get_model().get_streams()
    wanted = {i for i in streams.output_ids if i[-2] in {f"{k}_carrier_fluctuations" for k in KINDS}}
    data = store_bundle_numpy(streams,wanted).as_dict()
    found = {(i[-2][:3],i[-1]):np.broadcast_to(np.asarray(x),(size,)) for i,x in data.items()}
    return {k:np.stack([found[k,m] for m in MOSAS],axis=1)/sim.central_freq for k in KINDS},sim.aafilter_group_delay


def own_tdi(data,start,table,generation):
    eta,ok = eta_links_native(*(data[k] for k in KINDS),start_s=start,cadence_s=DT,delays=table,workers=4)
    use = np.flatnonzero(ok.all(axis=1))
    first,last = use[0],use[-1]+1
    r = michelson_xyz_native(eta[first:last],start_s=start+first*DT,cadence_s=DT,delays=table,
                             generation=generation,observable=Measurement.FRACTIONAL_FREQUENCY,workers=4)
    out = np.full((len(eta),3),np.nan)
    out[first:last] = r.xyz
    return out@ROTATION.T


def external_tdi(data,start,table,generation):
    n = len(data["sci"])
    t = start+DT*np.arange(n)
    delay,rate = {},{}
    for link in LINKS:
        delay[f"d_{link[::-1]}"],rate[f"d_{link[::-1]}"] = table.at(link,t)
    measured = {f"{k}_{m}":data[k][:,i] for k in KINDS for i,m in enumerate(MOSAS)}
    names = [getattr(michelson,f"{c}{generation}") for c in "XYZ"]
    return np.stack([c.build(delay,1/DT,delay_derivatives=rate,order=7)(measured,order=15,unit="frequency")
                     for c in names],axis=1)@ROTATION.T


def primitive_psd(f):
    shape = (2*np.pi*f/C_M_S)**2*(1+(DISPLACEMENT_KNEE/f)**4)
    psd = {k:v**2*shape for k,v in DISPLACEMENT.items()}
    psd["tm"] = (ACCELERATION/(2*np.pi*f*C_M_S))**2*(1+(TM_KNEE/f)**2)*(1+(f/TM_BREAK)**4)
    zero = np.zeros_like(f)
    return np.stack([psd.get(p.rsplit("_",1)[0],zero) for p in CARRIER_PRIMITIVES],axis=1)


def model_csd(f,tau,generation,omit=None):
    """A/E/T density from the LISA-Noise carrier graph, arms frozen at tau."""
    # Secondary noise carried by a locked laser cancels like laser noise.
    rows = np.zeros((18,39))
    for row,primitive,reception,value in carrier_terms(np.zeros(18),np.ones(6)):
        if reception is None:
            rows[row,primitive] += value
    k = {m:i for i,m in enumerate(MOSAS)}
    sci,ref,tmi = rows[:6],rows[6:12],rows[12:]
    eta = np.empty((len(f),6,39),complex)
    for n,link in enumerate(LINKS):
        here = link[::-1]
        local = sci[k[here]]+(ref[k[here]]-tmi[k[here]])/2
        remote = (ref[k[link]]-tmi[k[link]])/2
        if here in _CYCLIC:
            remote = remote+(ref[k[link]]-ref[k[_adjacent(link)]])/2
        else:
            local = local+(ref[k[_adjacent(here)]]-ref[k[here]])/2
        eta[:,n] = local+np.exp(-2j*np.pi*f*tau[n])[:,None]*remote
    h = ROTATION@static_michelson_transfer(f,tau,generation=generation)@eta
    kept = np.array([p.rsplit("_",1)[0]!=omit for p in CARRIER_PRIMITIVES])
    return (h*(kept*primitive_psd(f))[:,None])@h.conj().swapaxes(1,2)


def segments(x):
    """One Hann periodogram matrix per disjoint segment, one-sided."""
    count = len(x)//SEGMENT
    w = .5-.5*np.cos(2*np.pi*np.arange(SEGMENT)/SEGMENT)
    z = np.fft.rfft(x[:count*SEGMENT].reshape(count,SEGMENT,3)*w[:,None],axis=1)
    return 2*DT/np.sum(w**2)*z[...,:,None]*z[...,None,:].conj()


def autos(c):
    return np.einsum("...aa->...a",c).real


def agreement(x,f,use,expected):
    """Mean whitened CSD, identity if data and model agree, and its distance.

    Averages over blocks of 12 bins and one segment are nearly independent;
    their scatter gives the standard error of each matrix element.
    """
    w = whitened(segments(x)[:,use],expected)
    parts = np.array_split(w,w.shape[1]//12,axis=1)
    blocks = np.stack([b.mean(axis=1) for b in parts],axis=1).reshape(-1,3,3)
    mean,root = blocks.mean(axis=0),np.sqrt(len(blocks))
    i,j = np.triu_indices(3)
    a,b = np.triu_indices(3,1)
    real = (mean-np.eye(3))[i,j].real/(blocks[:,i,j].real.std(axis=0,ddof=1)/root)
    imag = mean[a,b].imag/(blocks[:,a,b].imag.std(axis=0,ddof=1)/root)
    r = autos(segments(x)[:,use]).mean(axis=0)/autos(expected)
    band = f[use]
    return dict(whitened_autos=autos(mean).tolist(),max_sigma=float(max(abs(real).max(),abs(imag).max())),
                power_over_model={f"{lo*1e3:g}-{hi*1e3:g} mHz":r[(band>=lo)&(band<hi)].mean(axis=0).tolist()
                                  for lo,hi in zip(SUBBANDS,SUBBANDS[1:])})


def run(directory,count,seed):
    started = time.perf_counter()
    size = count*SEGMENT+2*EDGE
    paths = [directory/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j+1}.oem" for j in range(3)]
    raw = NativeGeometry.from_esa_oem(paths,epoch_tcb=EPOCH,expected_sha256=HASHES)
    grid = np.arange(-3000.,size*DT+3001.,100.)
    table = raw.tabulate(DAY*86400.+grid)
    table = type(table)(grid,table.light_times_s,table.light_time_rates)
    steps = {}
    with tempfile.TemporaryDirectory() as tmp:
        orbit = Path(tmp)/"orbits.h5"
        write_orbits(orbit,table)
        tick = time.perf_counter()
        full,lag = simulate(orbit,size,seed,SECONDARY+["laser"])
        quiet,_ = simulate(orbit,size,seed,SECONDARY)
        steps["simulation_s"] = time.perf_counter()-tick
    inside = slice(EDGE,EDGE+count*SEGMENT)
    f = np.fft.rfftfreq(SEGMENT,DT)
    use = (f>=BAND[0])&(f<=BAND[1])
    source = SampleAxis(1/DT,4*SEGMENT)
    nodes = np.fft.rfftfreq(source.sample_count,DT)
    nodes = nodes[(nodes>=SOURCE_BAND[0])&(nodes<=SOURCE_BAND[1])]
    record = SampleAxis(1/DT,count*SEGMENT)
    sampling = EmpiricalSampling(record,SEGMENT,0,count,0,"hann",False)
    middle = (EDGE+(np.arange(count)+.5)*SEGMENT)*DT-lag
    tau = np.stack([table.at(link,middle)[0] for link in LINKS],axis=1)
    out = dict(versions={p:version(p) for p in ("lisainstrument","pytdi","numpy")},day=DAY,seed=seed,
               samples=size,sample_rate_hz=1/DT,segments=count,segment_s=SEGMENT*DT,band_hz=list(BAND),
               filter_group_delay_s=lag,
               laser_over_secondary_before_tdi=float(np.std(full["sci"][:,0])/np.std(quiet["sci"][:,0])),bins=int(use.sum()),generations={})
    for g in (1,2):
        own = own_tdi(full,-lag,table,g)[inside]
        ext = external_tdi(full,-lag,table,g)[inside]
        calm = own_tdi(quiet,-lag,table,g)[inside]
        late = own_tdi(full,0.,table,g)[inside]
        p = segments(own)[:,use]
        power = autos(p).mean(axis=0)

        def ratio(x):
            r = np.sqrt(autos(segments(x)[:,use]).mean(axis=0)/power)
            return dict(median=np.median(r,axis=0).tolist(),maximum=r.max(axis=0).tolist())
        def expected(omit=None):
            csd = np.stack([model_csd(nodes,x,g,omit) for x in tau])
            return expected_estimate(nodes,csd,source_axis=source,sampling=sampling)[use]
        theory = expected()
        rows = dict(own_minus_pytdi_over_noise=ratio(own-ext),laser_left_over_noise=ratio(own-calm),
                    laser_left_without_filter_delay=ratio(late-calm),
                    secondary_noise=agreement(calm,f,use,theory),
                    secondary_noise_if_model_omits_backlink=agreement(calm,f,use,expected("backlink"))["max_sigma"])
        if g==2:
            rows.update(all_noise=agreement(own,f,use,theory),all_noise_pytdi=agreement(ext,f,use,theory))
        out["generations"][f"TDI-{g}"] = rows
    out.update(steps,runtime_s=time.perf_counter()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return out


def check(out):
    for g,rows in out["generations"].items():
        # Rounding of absolute sample indices gave 2.5e-5 on two segments.
        assert max(rows["own_minus_pytdi_over_noise"]["median"])<5e-6
        assert rows["secondary_noise"]["max_sigma"]<4.5
    two = out["generations"]["TDI-2"]
    assert max(two["laser_left_over_noise"]["median"])<1e-3
    assert min(two["laser_left_without_filter_delay"]["median"])>.05
    assert max(two["all_noise"]["max_sigma"],two["all_noise_pytdi"]["max_sigma"])<4.5
    # TDI-1 does not cancel lasers on arms that move and differ.
    assert min(out["generations"]["TDI-1"]["laser_left_over_noise"]["median"])>.1


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    parser.add_argument("--segments",type=int,default=8)
    parser.add_argument("--seed",type=int,default=20270103)
    a = parser.parse_args()
    result = run(a.orbit_directory,a.segments,a.seed)
    print(json.dumps(result,indent=2))
    check(result)
