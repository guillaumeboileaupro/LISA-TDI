# SPDX-License-Identifier: GPL-3.0-only
"""Laser noise folded into the TDI band by the telemetry sampling, ESA CReMA orbits.

Beatnotes are filtered, then sampled at 4 Hz. Laser noise near multiples of
4 Hz appears in band. Its light times still turn the phase at the original
frequency, so TDI does not cancel it: only the filter can remove it. Same
noise model, orbits and segment as onboard_filter_pilot.py.

The physical simulation of LISA Instrument 2.3.0 runs at 16 Hz, so the bands
near 4 and 8 Hz are the only ones below its Nyquist frequency. Laser noise is
taken as white up to there. TDI interpolation between telemetry samples is
ideal. Levels are illustrative, NOT a mission calibration.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import resource
import time

import numpy as np
from lisa_tdi.native_broadband import NativeGeometry
from lisa_tdi.spectral_secondary import OnboardFilter
from finite_secondary_covariance_pilot import DAYS, normalized_error
from laser_locking_pilot import Epoch, free_lasers
from moving_arm_laser_pilot import EPOCH, HASHES, LASER_ASD_HZ
from onboard_filter_pilot import LOCK, covariance, direct_laser_covariance, kaiser_filter, onboard
from ranging_error_pilot import BINS, CADENCE, LASER, RATIO, SAMPLES

TELEMETRY_HZ = 4.
# 4 Hz + f, 4 Hz - f and 8 Hz - f; 8 Hz + f is above the simulated range.
BANDS = (1,-1,-2)
ATTENUATIONS_DB = (120.,160.,180.,200.,240.)


def per_bin(e,values):
    """Largest coordinate of each bin."""
    labels = e.observation.row_labels
    return np.array([max(v for v,r in zip(values,labels) if r[2]==k) for k in BINS])


def folded(e,h,other,bands,name=None):
    lasers = LASER if name is None else free_lasers(name)
    total = sum(np.diag(covariance(e,lasers,replace(h,telemetry_hz=TELEMETRY_HZ,alias=k),name)) for k in bands)
    return per_bin(e,total/other)


def epoch(day,native,filters):
    e = Epoch(day,native)
    unit = OnboardFilter((1.,),1.)
    other = np.diag(covariance(e,~LASER,unit))
    # One pair of bands at unit gain: any filter scales this by |H|^2.
    bare = {k:folded(e,unit,other,(1,-1),n) for k,n in (("free",None),(LOCK,LOCK))}
    test = OnboardFilter(np.arange(1.,6.)/15,.25,0.,TELEMETRY_HZ,1)
    error = float(normalized_error(covariance(e,LASER,test),direct_laser_covariance(e,test)))
    assert error < 1e-6
    results = {}
    for name,h in filters.items():
        after = np.diag(covariance(e,~LASER,h))
        results[name] = dict(free=float(np.max(folded(e,h,after,BANDS))),
                             **{LOCK:float(np.max(folded(e,h,after,BANDS,LOCK)))})
    return dict(day=day,direct_covariance_error=error,
        attenuation_db_for_one_percent={k:(10*np.log10(v/RATIO)).tolist() for k,v in bare.items()},
        folded_laser_variance_ratio=results)


def run(directory):
    started = time.perf_counter()
    paths = [directory/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j+1}.oem" for j in range(3)]
    native = NativeGeometry.from_esa_oem(paths,epoch_tcb=EPOCH,expected_sha256=HASHES)
    filters = {f"kaiser_{a:.0f}db":onboard(kaiser_filter(a,1.1,2.9),True) for a in ATTENUATIONS_DB}
    # Weakest attenuation over the 80 mHz that fold into the band.
    offsets = np.linspace(-.08,.08,65)

    def weakest(h,centre,side):
        f = centre+offsets[offsets*side>=0]
        return float(-20*np.log10(np.max(abs(h.gain(f)))))
    epochs = [epoch(day,native,filters) for day in DAYS]
    needed = {k:max(max(e["attenuation_db_for_one_percent"][k]) for e in epochs) for k in ("free",LOCK)}
    return dict(model="57-primitive clock-corrected TDI-2 AET, ESA CReMA 2.0, 4 Hz telemetry",
        limitations="illustrative levels, white laser noise up to 8 Hz, exact ranging, ideal TDI interpolation, no other folded noise",
        laser_asd_hz=LASER_ASD_HZ,telemetry_hz=TELEMETRY_HZ,bands=list(BANDS),
        bins_mhz=[1e3*k/(SAMPLES*CADENCE) for k in BINS],
        filters={k:dict(taps=len(h.coefficients),weakest_attenuation_db={"4_Hz":weakest(h,4.,0),"8_Hz":weakest(h,8.,-1)})
                 for k,h in filters.items()},
        attenuation_db_for_one_percent=needed,epochs=epochs,elapsed_s=time.perf_counter()-started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    print(json.dumps(run(parser.parse_args().orbit_directory),indent=2,allow_nan=False))
