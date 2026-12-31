# SPDX-License-Identifier: GPL-3.0-only
"""Laser noise left in clock-corrected TDI-2 by ranging errors, ESA CReMA orbits.

The light crosses the true delays; the processing uses delays wrong by a
constant bias per directed link. The noise model is the 57-primitive one of
split_carrier_pilot.py, with free-running lasers at 30 Hz/sqrt(Hz). Levels are
illustrative, NOT a mission calibration. The error is deterministic: random
ranging noise, locking and onboard filtering are absent.
"""
import argparse
from dataclasses import replace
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
from gw_core.time_varying_fourier import TimeVaryingFourierContract
from lisa_tdi.native_broadband import NativeGeometry
from lisa_tdi.optical_links import LINKS
from lisa_tdi.retarded import TabulatedDelays
from lisa_tdi.spectral_secondary import (SPLIT_SIDEBAND_CHANNELS as P, RangingError,
    SidebandCalibration, split_carrier_model)
from finite_secondary_covariance_pilot import (BASIS, BEAMS, CADENCE, DAYS, FIRST,
    direct_fourier, normalized_error)
from moving_arm_laser_pilot import CARRIER_HZ, EPOCH, HASHES, LASER_ASD_HZ
from split_carrier_pilot import (BUDGET, CALIBRATION, MODULATION_HZ, MOSAS, THIRD,
    expand_eta, quadrature, sideband_weights)

SAMPLES = 64
BINS = (2,4,8,12,16,20,24)  # 5 to 60 mHz
NODES = 1024
METRE = 1/C_M_S
RATIO = .01
# A bias pattern without symmetry, in metres, for the independent check.
CHECK_M = np.array([12.,-7.,3.,9.,-15.,5.])
LASER = np.char.startswith(np.array(P),"laser")
CLOCK = np.char.startswith(np.array(P),"clock")


def ranging_observation(day):
    """One 400 s Hann segment, bins spread over the band."""
    sampling = EmpiricalSampling(SampleAxis(1/CADENCE,SAMPLES),SAMPLES,0,1,0,"hann",True)
    return TimeVaryingFourierContract(FourierGeometry(sampling,BINS),("A","E","T"),
        Observable.FRACTIONAL_FREQUENCY,tuple(f"{c}-FF-ranging" for c in "AET"),
        f"ESA-CReMA-TCB-{EPOCH}+{day}d",FIRST,"zero-mean Gaussian ranging fixture")


def calibration(tab,t):
    """Beatnotes of the first reception sample, as in split_carrier_pilot."""
    m = MODULATION_HZ/CARRIER_HZ
    rates = np.array([tab.at(a[::-1],np.array([t]))[1][0] for a in MOSAS])
    reverse = [MOSAS.index(a[::-1]) for a in MOSAS]
    adjacent = [MOSAS.index(f"{a[0]}{THIRD(int(a[0]),int(a[1]))}") for a in MOSAS]
    gains = np.concatenate((CALIBRATION.clock_gains,
        np.array(CALIBRATION.clock_gains[:6])+(1-rates)*m[reverse]-m,
        np.array(CALIBRATION.clock_gains[6:12])+m[adjacent]-m))
    return SidebandCalibration(gains,CALIBRATION.optical_ratios,m)


def laser_oracle(tab,f,weights,times,bias_s,a):
    """Laser covariance from the uncombined eta terms, true and measured delays.

    Only the distant laser of SCI follows the true delay.
    """
    h = np.zeros((len(f),SAMPLES,3,6),complex)
    for row,(p,n) in enumerate(BEAMS):
        for sign,beam in ((1.,p+n),(-1.,n+p)):
            delay,jac = np.zeros(SAMPLES),np.ones(SAMPLES)
            for link in beam:
                sender,receiver = map(int,LINKS[link])
                tau,rate = tab.at(LINKS[link],times-delay)
                terms = expand_eta(receiver,sender)
                assert terms[0] == (True,f"laser_{sender}{receiver}",1.)
                emission = delay+(tau+bias_s[link])
                groups = [(delay,jac,[t for t in terms if not t[0]]),(delay+tau,jac*(1-rate),terms[:1]),
                          (emission,jac*(1-rate),[t for t in terms[1:] if t[0]])]
                for offset,weight,group in groups:
                    phase = sign*weight*np.exp(2j*np.pi*f[:,None]*(times-offset))
                    for _,name,c in group:
                        if name.startswith("laser"):
                            h[:,:,row,P.index(name)] += c*phase
                delay,jac = emission,jac*(1-rate)
    h = np.einsum("ab,ftbc->ftac",BASIS,h).reshape(len(f),-1,6)
    h = np.einsum("it,fta->fia",a,h)
    return np.einsum("fia,fa,fja->ij",h,weights[:,:6],h.conj(),optimize=True).real


def epoch(day,native,f,weights):
    times = (FIRST+np.arange(SAMPLES))*CADENCE
    grid = np.arange(-100.,times[-1]+40.,10.)
    raw = native.tabulate(day*86400.+grid)
    tab = TabulatedDelays(grid,raw.light_times_s,raw.light_time_rates)
    o = ranging_observation(day)
    cal = calibration(tab,times[0])
    options = dict(primitive_channels=P,grid_zero_s=0.,generation=2,model_id="CReMA ranging error",
        spectral_measure_id="illustrative sideband levels",**BUDGET)

    def covariance(mask,bias_m=None):
        c = cal if bias_m is None else replace(cal,ranging=RangingError(np.asarray(bias_m)*METRE))
        return split_carrier_model(o,tab,f,weights*mask,calibration=c,**options).covariance
    # The residual is about 1e-10 of the laser amplitude at the metre scale,
    # so binary64 rounding dominates there. Larger biases test the equations.
    errors = {}
    for name,scale,limit in (("metres",1.,1e-4),("kilometres",1e3,1e-6)):
        expected = laser_oracle(tab,f,weights,times,scale*CHECK_M*METRE,direct_fourier(o))
        errors[name] = float(normalized_error(covariance(LASER,scale*CHECK_M),expected))
        assert errors[name] < limit
    other = np.diag(covariance(~LASER))
    floor = np.diag(covariance(LASER))
    # Each link alone, biased by +-1 m: their mean removes the interference
    # with the flexing residual. Independent biases of equal rms add up.
    unit = np.eye(6)
    links = np.array([(np.diag(covariance(LASER,u))+np.diag(covariance(LASER,-u)))/2-floor for u in unit])
    ratio = links.sum(0)/other
    ten = (np.diag(covariance(LASER,10*unit[0]))+np.diag(covariance(LASER,-10*unit[0])))/2-floor
    quadratic = float(np.max(abs(ten/links[0]/100-1)))
    assert quadratic < 1e-3
    clock = float(np.max(np.diag(covariance(CLOCK,CHECK_M))/other))
    secondary = float(np.max(abs(np.diag(covariance(~LASER,CHECK_M))/other-1)))
    df = 1/(SAMPLES*CADENCE)
    table = {}
    for ch in o.channels:
        rows = {}
        for k in BINS:
            keep = [r[1] == ch and r[2] == k for r in o.row_labels]
            rows[f"{1e3*k*df:.3g}_mHz"] = float(np.max(ratio[keep]))
        table[ch] = rows
    worst = {ch:max(v.values()) for ch,v in table.items()}
    return dict(day=day,laser_covariance_error=errors,quadratic_scaling_error=quadratic,
        laser_variance_ratio_perfect_ranging=float(np.max(floor/other)),
        laser_variance_ratio_1m_rms=table,
        bias_rms_for_one_percent_m={ch:float(np.sqrt(RATIO/v)) for ch,v in worst.items()},
        clock_variance_ratio_check_pattern=clock,other_noise_relative_change_check_pattern=secondary)


def run(directory):
    started = time.perf_counter()
    paths = [directory/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j+1}.oem" for j in range(3)]
    native = NativeGeometry.from_esa_oem(paths,epoch_tcb=EPOCH,expected_sha256=HASHES)
    f,carrier = quadrature(NODES)
    epochs = [epoch(day,native,f,sideband_weights(f,carrier)) for day in DAYS]
    return dict(model="57-primitive clock-corrected TDI-2 AET, ESA CReMA 2.0, constant ranging biases",
        limitations="illustrative levels, free-running lasers, constant biases, no ranging noise, locking or filtering",
        laser_asd_hz=LASER_ASD_HZ,check_pattern_m=CHECK_M.tolist(),epochs=epochs,
        elapsed_s=time.perf_counter()-started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    print(json.dumps(run(parser.parse_args().orbit_directory),indent=2,allow_nan=False))
