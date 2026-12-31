# SPDX-License-Identifier: GPL-3.0-only
"""Glitches through clock-corrected TDI-2 AET, ESA CReMA orbits.

Shapes come from LISA-Noise, one glitch at a time: a test-mass velocity
change, a readout phase jump and a laser frequency step. Peaks are given for
unit amplitudes; the response is linear. Durations and amplitudes are
illustrative: no measured glitch catalogue is used, and no noise is added.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import resource
import time

import numpy as np
from lisa_noise.glitches import laser_glitch, mass_glitch, readout_glitch
from lisa_tdi.deterministic import tdi_signal
from lisa_tdi.native_broadband import NativeGeometry
from lisa_tdi.retarded import TabulatedDelays
from lisa_tdi.spectral_secondary import LaserLocking, RangingError
from finite_secondary_covariance_pilot import DAYS
from moving_arm_laser_pilot import CARRIER_HZ, EPOCH, HASHES
from ranging_error_pilot import METRE, calibration
from split_carrier_pilot import MOSAS

STEP_S,COUNT = .5,800
SHAPES_S = {"fast":(1.,5.),"slow":(5.,50.)}
ONSET_S = 60.
RANGING = RangingError(np.array([1.,-1.,1.,1.,-1.,1.])*METRE)
LOCK = LaserLocking.standard("N1-12")


def glitches(rise,decay):
    t = dict(onset_s=ONSET_S,rise_s=rise,decay_s=decay)
    laser = lambda m:laser_glitch(m,frequency_step_hz=1e6,carrier_hz=CARRIER_HZ,**t)
    return {"test mass, 1 pm/s":lambda m:mass_glitch(m,velocity_change_m_s=1e-12,**t),
        **{f"{k} readout, 1 pm":lambda m,k=k:readout_glitch(k,m,displacement_m=1e-12,**t) for k in ("sci","ref","tmi")},
        "laser, 1 MHz":laser}


def epoch(day,native):
    # Five more light times back for lasers in cascade.
    grid = np.arange(-150.,STEP_S*COUNT+40.,10.)
    raw = native.tabulate(day*86400.+grid)
    delays = TabulatedDelays(grid,raw.light_times_s,raw.light_time_rates)
    base = calibration(delays,0.)
    cases = {"exact ranging":base,"1 m ranging errors":replace(base,ranging=RANGING),
        "1 m ranging errors, N1-12":replace(base,ranging=RANGING,locking=LOCK)}
    result = {}
    for shape,times in SHAPES_S.items():
        result[shape] = {}
        for kind,make in glitches(*times).items():
            result[shape][kind] = {}
            for name,cal in cases.items():
                peaks = []
                for m in MOSAS:
                    g = make(m)
                    x = tdi_signal({g.primitive:g},delays,cal,start_s=0.,cadence_s=STEP_S,count=COUNT,max_paths=5_000_000)
                    assert not x[:int(ONSET_S/STEP_S)].any()
                    peaks.append(np.max(abs(x),axis=0))
                result[shape][kind][name] = dict(zip("AET",np.max(peaks,axis=0).tolist()))
    return dict(day=day,peak_fractional_frequency=result)


def run(directory):
    started = time.perf_counter()
    paths = [directory/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j+1}.oem" for j in range(3)]
    native = NativeGeometry.from_esa_oem(paths,epoch_tcb=EPOCH,expected_sha256=HASHES)
    return dict(model="TDI-2 AET, ESA CReMA 2.0, one LISA-Noise glitch at a time, worst of six MOSAs",
        limitations="illustrative shapes and amplitudes, synthetic beatnotes, no filter, no noise, no catalogue",
        rise_decay_s=SHAPES_S,cadence_s=STEP_S,samples=COUNT,epochs=[epoch(day,native) for day in DAYS],
        elapsed_s=time.perf_counter()-started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    print(json.dumps(run(parser.parse_args().orbit_directory),indent=2,allow_nan=False))
