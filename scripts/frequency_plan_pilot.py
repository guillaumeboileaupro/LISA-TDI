# SPDX-License-Identifier: GPL-3.0-only
"""Constant frequency plans over the mission and their noise, ESA CReMA orbits.

Every SCI and REF beatnote must stay between 5 and 25 MHz in magnitude, an
assumed phasemeter band. For the 36 locking configurations, linear programs
look for constant locking beatnotes satisfying this as long as possible. The
noise budget then uses planned beatnotes instead of the synthetic ones of
split_carrier_pilot.py. Sideband beatnotes and separation between beatnotes
are not constrained. Noise levels are illustrative. Needs SciPy.
"""
import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import resource
import time

import numpy as np
from scipy.optimize import linprog
from lisa_tdi.frequency_plan import FrequencyPlan
from lisa_tdi.native_broadband import NativeGeometry
from lisa_tdi.retarded import TabulatedDelays
from lisa_tdi.spectral_secondary import LaserLocking, SPLIT_SIDEBAND_CHANNELS as P, split_carrier_model
from finite_secondary_covariance_pilot import CADENCE, DAYS, FIRST
from laser_locking_pilot import free_lasers
from moving_arm_laser_pilot import CARRIER_HZ, EPOCH, HASHES
from ranging_error_pilot import SAMPLES, calibration, ranging_observation
from split_carrier_pilot import BUDGET, MODULATION_HZ, MOSAS, quadrature, sideband_weights

LOW_HZ,HIGH_HZ = 5e6,25e6
YEARS = 4.5
DAY = 86400.
CONFIGURATIONS = tuple(f"N{n}-{m}" for n in range(1,7) for m in MOSAS)
# REF beatnotes of a spacecraft are opposite; SCI beatnotes are all distinct.
BEATNOTES = tuple(f"SCI_{m}" for m in MOSAS)+("REF_12","REF_23","REF_31")
NODES = 1024


def linear_beatnotes(name,delays,times):
    """Beatnotes D(t) + A f for locking frequencies f of the locked lasers.

    Doppler shifts of the locking frequencies themselves, below 1 Hz, are
    left out here; the plan is checked with the full equations afterwards.
    """
    lock = LaserLocking.standard(name)
    free = [i for i,b in enumerate(lock.beams) if b != "cavity"]

    def beat(f,t):
        _,sci,ref = FrequencyPlan(lock,f,CARRIER_HZ).beatnotes(delays,t)
        return np.column_stack((sci,ref[:,[0,4,3]]))
    d = beat(np.zeros(6),times)
    a = np.column_stack([np.rint((beat(1e6*np.eye(6)[i],times[:1])-d[:1])[0]/1e6) for i in free])
    return lock,free,a,d


def best_plan(a,low,high,patterns,enough=np.inf):
    """Largest margin to the band edges, given Doppler extremes per beatnote.

    The search stops at the first pattern whose margin reaches enough.
    """
    best = (-np.inf,None)
    for s in patterns:
        # s (A f + D) stays between LOW + margin and HIGH - margin, in MHz.
        up = np.where(s > 0,high,-low)/1e6
        down = np.where(s > 0,low,-high)/1e6
        sa = s[:,None]*a
        one = np.ones((len(a),1))
        r = linprog(np.r_[np.zeros(a.shape[1]),-1.],A_ub=np.block([[sa,one],[-sa,one]]),
            b_ub=np.r_[HIGH_HZ/1e6-up,down-LOW_HZ/1e6],bounds=[(None,None)]*(a.shape[1]+1),method="highs")
        if r.status == 0 and -r.fun > best[0]:
            best = (-r.fun,r.x[:-1]*1e6)
            if best[0] >= enough:
                break
    return best


def sign_patterns():
    """Both ends of an arm have opposite signs when Doppler shifts vanish."""
    for s in product((1.,-1.),repeat=6):
        yield np.array([s[0],-s[0],s[1],-s[1],s[2],-s[2],*s[3:]])


def plans(name,delays,times):
    lock,free,a,d = linear_beatnotes(name,delays,times)
    patterns = list(sign_patterns())

    def solve(i,j,enough=np.inf):
        return best_plan(a,d[i:j].min(0),d[i:j].max(0),patterns,enough)
    year = int(np.searchsorted(times-times[0],365.25*DAY))
    # Greedy: keep each plan as long as possible, then change it.
    starts,i,first = [],0,None
    while i < len(times):
        lo,hi = i+1,len(times)
        if solve(i,hi,0.)[0] >= 0:
            lo = hi
        while hi-lo > 1:
            mid = (lo+hi)//2
            lo,hi = (mid,hi) if solve(i,mid,0.)[0] >= 0 else (lo,mid)
        if solve(i,lo,0.)[0] < 0:
            return dict(feasible=False)
        starts.append(float((times[i]-times[0])/DAY))
        i = lo
    margin,f = solve(0,year)
    full = solve(0,len(times))[0]
    out = dict(feasible=True,plan_count=len(starts),plan_start_days=starts,first_year_margin_mhz=float(margin),
        whole_period_margin_mhz=float(full))
    if margin >= 0:
        beat = np.zeros(6)
        beat[free] = f
        _,sci,ref = FrequencyPlan(lock,beat,CARRIER_HZ).beatnotes(delays,times[:year])
        size = abs(np.column_stack((sci,ref)))
        assert size.min() > LOW_HZ-10 and size.max() < HIGH_HZ+10
        out |= dict(first_year_locking_beatnotes_hz=dict(zip(MOSAS,beat.tolist())),
            first_year_range_mhz=[float(size.min()/1e6),float(size.max()/1e6)])
    return out


def budget(day,native,name,beat):
    """Noise added by clocks and their correction, planned against synthetic."""
    f,carrier = quadrature(NODES)
    weights = sideband_weights(f,carrier)
    times = (FIRST+np.arange(SAMPLES))*CADENCE
    grid = np.arange(-1000.,times[-1]+801.,100.)
    raw = native.tabulate(day*DAY+grid)
    tab = TabulatedDelays(grid,raw.light_times_s,raw.light_time_rates)
    o = ranging_observation(day)
    lock = LaserLocking.standard(name)
    family = np.array([p.rsplit("_",1)[0] for p in P])
    keep = ~np.char.startswith(np.array(P),"laser")|free_lasers(name)

    def diagonal(cal,mask):
        return np.diag(split_carrier_model(o,tab,f,weights*(mask&keep),calibration=cal,primitive_channels=P,
            grid_zero_s=0.,generation=2,model_id="CReMA frequency plan",
            spectral_measure_id="illustrative sideband levels",**BUDGET).covariance)
    extra = np.isin(family,("modulation","oms_sci_sb","oms_ref_sb"))
    clock = family == "clock"
    middle = times[SAMPLES//2]
    planned = FrequencyPlan(lock,beat,CARRIER_HZ).calibration(tab,MODULATION_HZ,middle,drift_span_s=1000.)
    cases = dict(synthetic=replace(calibration(tab,middle),locking=lock),planned=planned)
    out = {}
    for label,cal in cases.items():
        other = diagonal(cal,~(extra|clock))
        out[label] = dict(clock=float(np.max(diagonal(cal,clock)/other)),
            clock_correction=float(np.max(diagonal(cal,extra)/other)),
            largest_beatnote_mhz=float(np.max(np.abs(cal.clock_gains[:18]))*CARRIER_HZ/1e6))
    rates = np.abs(planned.drift.clock_gain_rates[:18])*CARRIER_HZ
    # Clock left if the correction keeps beatnotes measured one hour or day ago.
    frozen = {}
    for label,age in (("1_hour",3600.),("1_day",DAY)):
        old = replace(planned.drift,tracked=False,reference_s=float(middle-age))
        cal = replace(planned,drift=old)
        frozen[label] = float(np.max(diagonal(cal,clock)/diagonal(cal,~(extra|clock))))
    return dict(day=day,**out,largest_drift_hz_per_s=float(rates.max()),clock_with_old_beatnotes=frozen)


def run(directory,configurations=CONFIGURATIONS):
    started = time.perf_counter()
    paths = [directory/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j+1}.oem" for j in range(3)]
    native = NativeGeometry.from_esa_oem(paths,epoch_tcb=EPOCH,expected_sha256=HASHES)
    grid = np.arange(-.25,YEARS*365.25+.3,.25)*DAY
    raw = native.tabulate(grid)
    delays = TabulatedDelays(grid,raw.light_times_s,raw.light_time_rates)
    times = np.arange(0.,YEARS*365.25,1.)*DAY
    found = {name:plans(name,delays,times) for name in configurations}
    elapsed = time.perf_counter()-started
    good = {k:v for k,v in found.items() if v.get("first_year_margin_mhz",-1.) >= 0}
    noise = {}
    if good:
        name = "N1-12" if "N1-12" in good else max(good,key=lambda k:good[k]["first_year_margin_mhz"])
        beat = list(good[name]["first_year_locking_beatnotes_hz"].values())
        noise = {name:[budget(day,native,name,beat) for day in DAYS]}
    return dict(model="constant locking beatnotes, ESA CReMA 2.0, full TDI-2 AET noise of 57 primitives",
        limitations="assumed 5-25 MHz band on SCI and REF only, daily sampling, illustrative noise levels",
        band_mhz=[LOW_HZ/1e6,HIGH_HZ/1e6],years=YEARS,
        max_doppler_mhz=(np.abs(raw.light_time_rates).max(0)*CARRIER_HZ/1e6).tolist(),
        configurations=found,noise=noise,search_s=elapsed,elapsed_s=time.perf_counter()-started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    parser.add_argument("--configurations",nargs="+",choices=CONFIGURATIONS,default=CONFIGURATIONS)
    args = parser.parse_args()
    print(json.dumps(run(args.orbit_directory,args.configurations),indent=2,allow_nan=False))
