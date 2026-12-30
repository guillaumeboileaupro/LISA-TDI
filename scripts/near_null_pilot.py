# SPDX-License-Identifier: GPL-3.0-only
"""ESA CReMA precision of the spectral covariance in TDI-2 near-null bands.

Four measurements, at the start of a record and about three days
into it, against an independent extended-precision transfer:
- single tones at transfer nulls n/(4 L) and at low frequency, up to 1 Hz;
- five-bin bands at nulls with 4096 s Hann segments, leakage and exact NLL;
- the same for bins 2..6 (0.5 to 1.5 mHz). Bin 1 is excluded: removing the
  mean of a Hann segment leaves an unwindowed term in its real coordinate,
  which collects the whole band; that share is reported separately;
- laser cancellation in the split carrier model at the same nulls.

The start of the record is compared in full for the first epoch only.

Levels are the illustrative ones of the split carrier pilot, NOT a mission
calibration. Bands integrate only the neighbouring frequencies stated
below; the changes when their reach or node density doubles are reported. The oracle shares
the tabulated geometry, so this tests arithmetic, not the ephemeris.
"""
import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
from gw_constants import C_M_S
from gw_core.contracts import SampleAxis
from gw_core.periodogram import Observable
from gw_core.spectral_provenance import EmpiricalSampling
from gw_core.stationary_fourier import FourierGeometry
from gw_core.time_varying_fourier import TimeVaryingFourierContract, observe_time_varying_fourier
from lisa_tdi.native_broadband import NativeGeometry
from lisa_tdi.optical_links import LINKS
from lisa_tdi.retarded import TabulatedDelays
from lisa_tdi.spectral_secondary import (SPLIT_CARRIER_CHANNELS as P, spectral_secondary_covariance_block,
    spectral_secondary_model, split_carrier_block)
from finite_secondary_covariance_pilot import BEAMS, DAYS, REVERSE, normalized_error
from moving_arm_laser_pilot import CARRIER_HZ, EPOCH, HASHES, LASER_ASD_HZ
from split_carrier_pilot import ACCELERATION, CALIBRATION, DISPLACEMENT

L = np.longdouble
PI = L("3.14159265358979323846264338327950288")
BASIS = np.array([[2,-1,-1],[0,-1,1],[1,1,1]],L)/np.sqrt(np.array([6,2,3],L))[:,None]
LATE_S = 259072.
BUDGET = dict(max_working_bytes=1_000_000_000,max_terms=20_000_000_000)
TONE = dict(rate=2.,samples=256)
TONE_NULLS = (1,2,3,8,16,24,32)
LOW_HZ = (1e-4,1e-3)
WINDOW = dict(rate=.5,samples=2048)
BAND_NULLS = (2,8)
# Neighbourhood in Fourier bins on each side, and nodes per bin.
REACH,NODES = 32,2
# T is so quiet at low frequency that its leakage arrives from further away.
LOW_BIN,LOW_REACH = 4,128
# Retained laser of the receiving spacecraft (local) and sender (delayed).
KEPT = {1:P.index("laser_12"),2:P.index("laser_23"),3:P.index("laser_31")}


def link_delay(tab,j,q):
    """Cubic Hermite light time and rate in extended precision."""
    x = tab.times_s
    i = np.clip(np.searchsorted(x,q.astype(float),side="right")-1,0,len(x)-2)
    h = x[i+1].astype(L)-x[i]
    u = (q-x[i])/h
    a,b,va,vb = (v.astype(L) for v in (tab.light_times_s[i,j],tab.light_times_s[i+1,j],
                                      tab.light_time_rates[i,j],tab.light_time_rates[i+1,j]))
    c2 = 3*(b-a)-h*(2*va+vb)
    c3 = -2*(b-a)+h*(va+vb)
    return a+u*(h*va+u*(c2+u*c3)),va+u*(2*c2+3*u*c3)/h


def secondary(link):
    return ((link,1),(6+link,1)),((6+REVERSE[link],1),)


def laser(link):
    sender,receiver = int(LINKS[link][0]),int(LINKS[link][1])
    return ((KEPT[receiver],-1),),((KEPT[sender],1),)


def transfer(tab,t,f,terms,drivers):
    """Extended-precision (frequency, sample, AET, driver) response to tones."""
    h = np.zeros((len(f),len(t),3,drivers),dtype=np.clongdouble)
    w = -2j*PI*f.astype(L)[:,None]
    for row,(p,n) in enumerate(BEAMS):
        for sign,beam in ((1,p+n),(-1,n+p)):
            delay,jac = np.zeros(len(t),L),np.ones(len(t),L)
            phase = np.ones((len(f),len(t)),np.clongdouble)
            for link in beam:
                here,there = terms(link)
                for a,c in here:
                    h[:,:,row,a] += sign*c*jac*phase
                tau,rate = link_delay(tab,link,t-delay)
                delay,jac = delay+tau,jac*(1-rate)
                phase = np.exp(w*delay)
                for a,c in there:
                    h[:,:,row,a] += sign*c*jac*phase
    return np.einsum("ab,ftbk->ftak",BASIS,h)


def contract(rate,samples,bins,count):
    sampling = EmpiricalSampling(SampleAxis(rate,samples*count),samples,0,count,0,"hann",True)
    return TimeVaryingFourierContract(FourierGeometry(sampling,bins),("A","E","T"),
        Observable.FRACTIONAL_FREQUENCY,("A-near-null","E-near-null","T-near-null"),
        f"ESA-CReMA-TCB-{EPOCH}",0,"zero-mean Gaussian secondary fixture")


def fourier(samples,bins):
    i = np.arange(samples,dtype=L)
    w = L(.5)-L(.5)*np.cos(2*PI*i/samples)
    w /= np.sqrt((w*w).sum())
    a = np.concatenate([[w*np.cos(2*PI*(i*k%samples)/samples),-w*np.sin(2*PI*(i*k%samples)/samples)] for k in bins])
    return a-a.mean(axis=1)[:,None]


def oracle(tab,start,rate,samples,bins,f,weights,terms=secondary):
    t = L(start)+np.arange(samples,dtype=L)/L(rate)
    a = fourier(samples,bins)
    c = np.zeros((6*len(bins),)*2,L)
    for k in range(0,len(f),32):
        sl = slice(k,k+32)
        h = transfer(tab,t,f[sl],terms,weights.shape[1])
        h *= np.exp(2j*PI*f[sl].astype(L)[:,None]*t)[:,:,None,None]
        g = np.einsum("rt,ftak->fark",a,h).reshape(h.shape[0],-1,weights.shape[1])
        g *= np.sqrt(weights[sl].astype(L))[:,None,:]
        c += np.einsum("fik,fjk->ij",g,g.conj()).real
    return c.astype(float)


def kernel(tab,start,rate,samples,bins,f,weights):
    first = int(start*rate/samples)
    assert first*samples/rate==start
    o = contract(rate,samples,bins,first+1)
    options = dict(left=(first,1),right=(first,1),grid_zero_s=0.,generation=2,model_id="near null",
                   spectral_measure_id="illustrative levels",**BUDGET)
    if weights.shape[1]==12:
        return spectral_secondary_covariance_block(o,tab,f,weights,**options).covariance
    return split_carrier_block(o,tab,f,weights,calibration=CALIBRATION,primitive_channels=P,**options).covariance


def secondary_weights(f,df):
    """OMS then TM, one-sided integrated variances per node."""
    oms = (2*np.pi*f*DISPLACEMENT["oms_sci"]/C_M_S)**2
    tm = (ACCELERATION/(2*np.pi*f*C_M_S))**2
    return df*np.repeat(np.column_stack((oms,tm)),6,axis=1)


def by_channel(got,ref):
    e = abs(np.diag(got)/np.diag(ref)-1).reshape(3,-1).max(axis=1)
    return dict(zip("AET",map(float,e)))


def tones(tab,arm,start):
    out = {}
    for name,f in [(f"{x*1e3:g}_mHz",x) for x in LOW_HZ]+[(f"null_{n}",n/(4*arm)) for n in TONE_NULLS]:
        bins = (max(1,round(f*TONE["samples"]/TONE["rate"])),)
        node,unit = np.array([f]),np.ones((1,12))
        got = kernel(tab,start,**TONE,bins=bins,f=node,weights=unit)
        ref = oracle(tab,start,**TONE,bins=bins,f=node,weights=unit)
        out[name] = dict(frequency_hz=float(f),relative_error=by_channel(got,ref))
    return out


def band_nodes(low,high,density):
    """Midpoint nodes between two Fourier bins, above the 0.1 mHz model limit."""
    df = WINDOW["rate"]/WINDOW["samples"]/density
    f = (np.arange(max(0,low)*density,min(WINDOW["samples"]//2,high)*density)+.5)*df
    f = f[f>1e-4]
    return f,secondary_weights(f,df)


def bands(tab,arm,start):
    df = WINDOW["rate"]/WINDOW["samples"]
    out = {}
    centers = [(f"null_{n}",round(n/(4*arm)/df)) for n in BAND_NULLS]
    for name,center in centers+[("low",LOW_BIN)]:
        bins = tuple(range(center-2,center+3))
        def model(reach,density):
            f,w = band_nodes(center-reach,center+reach,density)
            return kernel(tab,start,**WINDOW,bins=bins,f=f,weights=w)
        reach,density = LOW_REACH if name=="low" else REACH,NODES
        f,w = band_nodes(center-reach,center+reach,density)
        got = model(reach,density)
        ref = oracle(tab,start,**WINDOW,bins=bins,f=f,weights=w)
        sd = np.sqrt(np.diag(ref))
        corr = ref/sd[:,None]/sd
        z = np.linalg.cholesky(corr)@np.random.default_rng(20261230).standard_normal(len(sd))
        def nll(c):
            r = c/sd[:,None]/sd
            return .5*(len(z)*np.log(2*np.pi)+2*np.log(sd).sum()+np.linalg.slogdet(r)[1]+z@np.linalg.solve(r,z))
        entry = dict(center_hz=center*df,covariance_error=normalized_error(got,ref),
            diagonal_error=by_channel(got,ref),nll_error=float(abs(nll(got)-nll(ref))),
            correlation_condition=float(np.linalg.cond(corr)))
        entry["doubled_nodes_change"] = normalized_error(got,model(reach,2*density))
        entry["doubled_reach_change"] = normalized_error(got,model(2*reach,density))
        if start==0.:
            # Strict native likelihood on the same data, first segment only.
            o = contract(**WINDOW,bins=bins,count=1)
            a = np.kron(np.eye(3),fourier(WINDOW["samples"],bins).astype(float))
            x = np.linalg.lstsq(a,z*sd,rcond=None)[0].reshape(3,-1).T
            data = observe_time_varying_fourier(x,o,**BUDGET)
            model = spectral_secondary_model(o,tab,f,w,grid_zero_s=0.,generation=2,model_id="near null",
                                            spectral_measure_id="illustrative levels",**BUDGET)
            entry["native_nll_error"] = float(abs(model.nll(data,**BUDGET)-nll(ref)))
        out[name] = entry
    return out


def first_bin_leakage(tab):
    """Share of the bin 1 real variance collected above bin 11, per channel."""
    def power(high):
        f,w = band_nodes(0,high,NODES)
        return np.diag(kernel(tab,0.,**WINDOW,bins=(1,),f=f,weights=w))[::2]
    return dict(zip("AET",map(float,1-power(11)/power(WINDOW["samples"]//2))))


def laser_null(tab,arm,start):
    """Laser variance over secondary noise at the deepest nulls, single tones."""
    out = {}
    for n in (2,8):
        f = np.array([n/(4*arm)])
        bins = (round(f[0]*TONE["samples"]/TONE["rate"]),)
        w = np.zeros((1,39))
        w[0,:6] = (LASER_ASD_HZ/CARRIER_HZ)**2
        got = kernel(tab,start,**TONE,bins=bins,f=f,weights=w)
        ref = oracle(tab,start,**TONE,bins=bins,f=f,weights=w,terms=laser)
        noise = oracle(tab,start,**TONE,bins=bins,f=f,weights=secondary_weights(f,1.))
        ratio = lambda c: float(np.max(np.diag(c)/np.diag(noise)))
        out[f"null_{n}"] = dict(kernel=ratio(got),reference=ratio(ref))
    return out


def run(directory):
    if np.finfo(L).eps>1.1e-19:
        raise RuntimeError("the oracle needs 80-bit or wider long double")
    started = time.perf_counter()
    paths = [directory/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j+1}.oem" for j in range(3)]
    native = NativeGeometry.from_esa_oem(paths,epoch_tcb=EPOCH,expected_sha256=HASHES)
    # Late segments start on a boundary of both window lengths.
    late = dict(tones=LATE_S,bands=63*WINDOW["samples"]/WINDOW["rate"],laser=LATE_S)
    epochs = []
    for day in DAYS:
        grid = np.arange(-200.,LATE_S+5000.,100.)
        raw = native.tabulate(day*86400.+grid)
        tab = TabulatedDelays(grid,raw.light_times_s,raw.light_time_rates)
        arm = float(tab.light_times_s[2].mean())
        first = day==DAYS[0]
        entry = dict(day=day,mean_arm_s=arm)
        for when in ("start","late"):
            at = {k:0. if when=="start" else v for k,v in late.items()}
            entry[when] = dict(tones=tones(tab,arm,at["tones"]),laser=laser_null(tab,arm,at["laser"]))
            if first or when=="late":
                entry[when]["bands"] = bands(tab,arm,at["bands"])
        if first:
            entry["first_bin_leaked_fraction"] = first_bin_leakage(tab)
        epochs.append(entry)
    return dict(model="reduced OMS/TM and split carrier lasers, TDI-2 AET, ESA CReMA 2.0",
        limitations="illustrative levels, shared tabulated geometry, neighbouring frequencies only",
        late_start_s=late,tone_sampling=TONE,band_sampling=WINDOW,
        neighbourhood_bins=REACH,nodes_per_bin=NODES,epochs=epochs,summary=summary(epochs),
        elapsed_s=time.perf_counter()-started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def summary(epochs):
    out = {}
    for when in ("start","late"):
        tone = [(k,max(v["relative_error"].values())) for e in epochs for k,v in e[when]["tones"].items()]
        band = [v for e in epochs for v in e[when].get("bands",{}).values()]
        las = [v for e in epochs for v in e[when]["laser"].values()]
        out[when] = dict(tone_0p1_mHz=max(x for k,x in tone if k=="0.1_mHz"),
            tone_1_mHz=max(x for k,x in tone if k=="1_mHz"),tone_nulls=max(x for k,x in tone if "null" in k),
            **{f"band_{k}":max(v[k] for v in band) for k in ("covariance_error","nll_error",
                "correlation_condition","doubled_nodes_change")},
            **{f"{name}_doubled_reach_change":max(b["doubled_reach_change"] for e in epochs
                for k,b in e[when].get("bands",{}).items() if (k=="low")==(name=="low_band")) for name in ("null_band","low_band")},
            laser_ratio_error=max(abs(v["kernel"]/v["reference"]-1) for v in las),
            laser_kernel=max(v["kernel"] for v in las),laser_reference=max(v["reference"] for v in las))
    out["native_nll_error"] = max(v["native_nll_error"] for v in epochs[0]["start"]["bands"].values())
    return out


def check(s):
    for when in ("start","late"):
        v = s[when]
        assert v["tone_0p1_mHz"] < 1e-5 and v["tone_1_mHz"] < 1e-10 and v["tone_nulls"] < 1e-9
        assert v["band_covariance_error"] < 1e-10 and v["band_nll_error"] < 1e-7
        assert v["laser_ratio_error"] < 1e-2
        assert v["band_doubled_nodes_change"] < 1e-3 and v["null_band_doubled_reach_change"] < 1e-2
        # Truncated leakage of the quiet T channel, not an arithmetic error.
        assert v["low_band_doubled_reach_change"] < .1
    assert s["native_nll_error"] < 1e-7


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    parser.add_argument("--no-check",action="store_true",help="report without enforcing tolerances")
    args = parser.parse_args()
    result = run(args.orbit_directory)
    print(json.dumps(result,indent=2,allow_nan=False))
    if not args.no_check:
        check(result["summary"])
