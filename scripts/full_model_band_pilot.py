# SPDX-License-Identifier: GPL-3.0-only
"""ESA CReMA block-banded likelihood of the clock-corrected split carriers.

All 57 primitives of the SCI/REF/TMI carriers and SCI/REF sidebands, with
Doppler beatnotes that drift linearly and are tracked by the correction. The
truncation error is measured as in block_band_pilot.py: exactly on dense
records, and by sampling against a wider band on a longer one.

Levels are the illustrative ones of the split carrier pilot, NOT a mission
calibration, and extend below the specified band. The modulation noise follows
the LISA Instrument f^(2/3) power law down to 0 Hz. That law is not smooth at
0 Hz, so segments stay correlated farther than with the other noises; a
control replaces it with f^2.
"""
import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
from gw_constants import C_M_S
from lisa_tdi.native_broadband import NativeGeometry
from lisa_tdi.retarded import TabulatedDelays
from lisa_tdi.spectral_secondary import SPLIT_SIDEBAND_CHANNELS, BeatnoteDrift, SidebandCalibration
from block_band_pilot import (BUDGET, OVERLAP, RATE, SAMPLES, SHORT, Noise, band, native_band,
    observation, truncation)
from finite_secondary_covariance_pilot import DAYS
from moving_arm_laser_pilot import CARRIER_HZ, EPOCH, HASHES, LASER_ASD_HZ
from split_carrier_pilot import (ACCELERATION, CALIBRATION, CLOCK_FLICKER, DISPLACEMENT, MODULATION_HZ,
    MOSAS, P, THIRD, sideband_weights)

WIDTHS = (2,3,4,6)
WIDE,WIDE_NODES,DRAWS = 12,2048,200
LOW = tuple(range(2,7))


def weights(f,df):
    psd = dict(laser=np.full(len(f),(LASER_ASD_HZ/CARRIER_HZ)**2),
               tm=(ACCELERATION/(2*np.pi*f*C_M_S))**2,clock=CLOCK_FLICKER/f)
    psd |= {k:(2*np.pi*f*v/C_M_S)**2 for k,v in DISPLACEMENT.items()}
    # sideband_weights reads the node spacing from two nodes at least.
    return sideband_weights(f,df*np.stack([psd[x.rsplit("_",1)[0]] for x in P],axis=1))


def smooth_weights(f,df):
    """Control: modulation noise as f^2, equal to the model at 10 mHz."""
    w = weights(f,df)
    w[:,39:45] *= ((f/1e-2)**(4/3))[:,None]
    return w


def calibration(tab,duration):
    """Free-running lasers: beatnotes and drifts from the light-time rates."""
    rate,later = (np.array([tab.at(x[::-1],np.array([t]))[1][0] for x in MOSAS]) for t in (0.,duration))
    drift = (later-rate)/duration
    m = MODULATION_HZ/CARRIER_HZ
    laser = np.array(CALIBRATION.optical_ratios)
    remote = [MOSAS.index(x[::-1]) for x in MOSAS]
    adjacent = [MOSAS.index(f"{x[0]}{THIRD(int(x[0]),int(x[1]))}") for x in MOSAS]
    gains,rates = [],[]
    for beam in (laser,laser+m):
        sci,ref = (1-rate)*beam[remote]-beam,beam[adjacent]-beam
        gains += [sci,ref]+([ref] if beam is laser else [])
        rates += [-drift*beam[remote],0*ref]+([0*ref] if beam is laser else [])
    return SidebandCalibration(np.concatenate(gains),laser,m,
        BeatnoteDrift(np.concatenate(rates),0.,True))


def long_record(tab,segments,workers,noise):
    o = observation(LOW,segments)
    started = time.perf_counter()
    wide = band(o,tab,WIDE_NODES,WIDE,workers,noise=noise)
    seconds = time.perf_counter()-started
    reference = wide.factor(**BUDGET)

    def moments(b):
        try:
            factor = b.factor(**BUDGET)
        except ValueError as error:
            # Too narrow a band stops being a covariance as records lengthen.
            assert "positive definite" in str(error)
            return dict(rejected=True)
        mean,std = reference.nll_difference(factor,draws=DRAWS,seed=1)
        return dict(mean_nll_difference=mean,std_nll_difference=std)
    out = {w:moments(wide.narrow(w)) for w in WIDTHS+(8,)}
    coarse = band(o,tab,WIDE_NODES//2,WIDTHS[-1],workers,noise=noise)
    return dict(segments=segments,coordinates=o.dimension,duration_s=o.geometry.used_samples/RATE,
        wide_bandwidth=WIDE,wide_covariance_s=seconds,workers=workers,bandwidth=out,
        halved_nodes_and_widest_band=moments(coarse))


def run(directory,workers,days,lengths):
    started = time.perf_counter()
    paths = [directory/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j+1}.oem" for j in range(3)]
    native = NativeGeometry.from_esa_oem(paths,epoch_tcb=EPOCH,expected_sha256=HASHES)

    def setup(day,duration):
        grid = np.arange(-200.,duration+200.,100.)
        raw = native.tabulate(day*86400.+grid)
        tab = TabulatedDelays(grid,raw.light_times_s,raw.light_time_rates)
        return tab,Noise(SPLIT_SIDEBAND_CHANNELS,weights,calibration(tab,duration))
    epochs = []
    for day in DAYS:
        tab,noise = setup(day,5000.)
        null = round(2/(4*float(tab.light_times_s[0].mean()))*SAMPLES/RATE)
        entry = dict(day=day,**{name:truncation(tab,b,SHORT,workers,(1,)+WIDTHS,noise=noise)
                    for name,b in (("low",LOW),("null",tuple(range(null-2,null+3))))})
        if day==DAYS[0]:
            entry["native"] = native_band(tab,LOW,workers,noise)
            control = truncation(tab,LOW,SHORT,workers,WIDTHS,
                noise=Noise(SPLIT_SIDEBAND_CHANNELS,smooth_weights,noise.calibration))
            tab,noise = setup(day,max(lengths)*(SAMPLES-OVERLAP)/RATE+2000.)
            growth = [truncation(tab,LOW,n,workers,WIDTHS+(8,),noise=noise) for n in lengths]
        epochs.append(entry)
    tab,noise = setup(DAYS[0],days*86400.+1000.)
    segments = int(days*86400*RATE)//(SAMPLES-OVERLAP)-1
    return dict(model="57-primitive split carriers, tracked sideband clock correction, TDI-2 AET, ESA CReMA 2.0",
        limitations="illustrative levels extended to 0 Hz, perfect ranging and beatnotes, linear drift, no locking",
        sampling=dict(rate_hz=RATE,segment_samples=SAMPLES,overlap_samples=OVERLAP),low_bins=LOW,
        epochs=epochs,smooth_modulation_control=control,growth=growth,
        long_record=long_record(tab,segments,workers,noise),
        elapsed_s=time.perf_counter()-started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def check(result):
    std = lambda r,w:r["bandwidth"][w]["std_nll_difference"]
    native = result["epochs"][0]["native"]
    assert native["bandwidth_one_rejected"] and native["full_band_nll_error"] < 1e-7
    for e in result["epochs"]:
        assert std(e["low"],6) < 1e-7 and std(e["null"],2) < 1e-6
        assert "std_nll_difference" not in e["low"]["bandwidth"][1]
    assert std(result["smooth_modulation_control"],2) < 1e-3*std(result["epochs"][0]["low"],2)
    assert all(std(r,8) < 1e-4 for r in result["growth"])
    assert std(result["long_record"],8) < 1e-1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--record-days",type=float,default=.1)
    parser.add_argument("--growth-segments",type=int,nargs="+",default=[16],help="lengths of the longer dense records")
    args = parser.parse_args()
    result = run(args.orbit_directory,args.workers,args.record_days,args.growth_segments)
    print(json.dumps(result,indent=2,allow_nan=False))
    check(result)
