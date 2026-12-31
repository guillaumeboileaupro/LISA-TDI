# SPDX-License-Identifier: GPL-3.0-only
"""Laser noise left in clock-corrected TDI-2 by onboard filters, ESA CReMA orbits.

Each beatnote is filtered on board before TDI delays it. When arms move, the
received light crosses the filter at a Doppler-shifted frequency and local
light does not, so laser noise no longer cancels exactly. Ranging is exact.
Same noise model, orbits and segment as ranging_error_pilot.py.

Only in-band effects are computed here. Laser noise folded by the telemetry
sampling is in aliasing_pilot.py. Noise levels are
illustrative, NOT a mission calibration.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import resource
import time

import numpy as np
from gw_constants import C_M_S
from lisa_tdi.native_broadband import NativeGeometry
from lisa_tdi.optical_links import LINKS
from lisa_tdi.spectral_secondary import LaserLocking, OnboardFilter, split_carrier_model
from lisa_tdi.spectral_secondary import SPLIT_SIDEBAND_CHANNELS as P
from finite_secondary_covariance_pilot import (BASIS, BEAMS, CADENCE, DAYS, FIRST, direct_fourier,
    normalized_error)
from laser_locking_pilot import Epoch, free_lasers
from moving_arm_laser_pilot import EPOCH, HASHES, LASER_ASD_HZ
from ranging_error_pilot import BINS, LASER, RATIO, SAMPLES
from split_carrier_pilot import BUDGET, expand_eta

RATE_HZ = 16.
LOCK = "N1-12"


def kaiser_filter(attenuation_db,low_hz,high_hz):
    """Low-pass Kaiser window design at RATE_HZ, unit gain at 0 Hz.

    240 dB from 1.1 to 2.9 Hz is the LISA Instrument 2.3.0 default.
    """
    width = 2*(high_hz-low_hz)/RATE_HZ
    count = int(np.ceil((attenuation_db-7.95)/2.285/(np.pi*width)+1))
    m = np.arange(count)-(count-1)/2
    h = np.sinc((low_hz+high_hz)/RATE_HZ*m)*np.kaiser(count,.1102*(attenuation_db-8.7))
    return h/h.sum()


def onboard(h,compensated,interval=1/RATE_HZ):
    return OnboardFilter(h,interval,(len(h)-1)/2*interval if compensated else 0.)


def direct_laser_covariance(e,h):
    """Laser covariance summed tap by tap, each with its own light time.

    Unlike the kernel, this does not assume that delays vary linearly over
    the filter length. A folded band has its true frequency on board, then
    loses shift_hz at the telemetry sampling.
    """
    times = (FIRST+np.arange(SAMPLES))*CADENCE
    x = np.zeros((len(e.f),SAMPLES,3,6),complex)

    def add(row,weight,epochs,terms,sampled):
        phase = weight*np.exp(2j*np.pi*(e.f[:,None]*epochs+h.shift_hz*(epochs-sampled)))
        for _,name,c in terms:
            if name.startswith("laser"):
                x[:,:,row,P.index(name)] += c*phase
    for row,(p,n) in enumerate(BEAMS):
        for sign,beam in ((1.,p+n),(-1.,n+p)):
            delay,jac = np.zeros(SAMPLES),np.ones(SAMPLES)
            for link in beam:
                sender,receiver = map(int,LINKS[link])
                terms = expand_eta(receiver,sender)
                tau,rate = e.delays.at(LINKS[link],times-delay)
                for tap,lag in zip(h.coefficients,h.lags_s):
                    here = times-delay-lag
                    add(row,sign*jac*tap,here,[t for t in terms if not t[0]],times-delay)
                    # Received light, then terms delayed by the processing.
                    late,slope = e.delays.at(LINKS[link],here)
                    add(row,sign*jac*(1-slope)*tap,here-late,terms[:1],times-delay)
                    add(row,sign*jac*(1-rate)*tap,here-tau,[t for t in terms[1:] if t[0]],times-delay-tau)
                delay,jac = delay+tau,jac*(1-rate)
    x = np.einsum("ab,ftbc->ftac",BASIS,x).reshape(len(e.f),-1,6)
    x = np.einsum("it,fta->fia",direct_fourier(e.observation),x)
    return np.einsum("fia,fa,fja->ij",x,e.weights[:,:6],x.conj(),optimize=True).real


def covariance(e,mask,h,name=None):
    cal = replace(e.calibration,filtering=h,locking=name and LaserLocking.standard(name))
    return split_carrier_model(e.observation,e.delays,e.f,e.weights*mask,calibration=cal,
        primitive_channels=P,grid_zero_s=0.,generation=2,model_id="CReMA onboard filter",
        spectral_measure_id="illustrative sideband levels",**BUDGET).covariance


def ratio(e,h,name=None):
    """Laser over other filtered noise, largest coordinate."""
    lasers = LASER if name is None else free_lasers(name)
    return float(np.max(np.diag(covariance(e,lasers,h,name))/np.diag(covariance(e,~LASER,h,name))))


def epoch(day,native,filters):
    e = Epoch(day,native)
    slopes = np.array([e.delays.at(l,np.array([FIRST*CADENCE]))[1][0] for l in LINKS])
    # Pure time-stamp delay of one second: the residual scales as its square.
    lag = OnboardFilter((1.,),1.,-1.)
    unit = {k:ratio(e,lag,n) for k,n in (("free",None),(LOCK,LOCK))}
    ten = ratio(e,OnboardFilter((1.,),1.,-10.))
    quadratic = abs(ten/unit["free"]/100-1)
    # A long asymmetric filter tests the kernel's linear-delay assumption.
    test = OnboardFilter(np.arange(1.,12.)/66,1.,0.)
    error = float(normalized_error(covariance(e,LASER,test),direct_laser_covariance(e,test)))
    assert error < 1e-4
    return dict(day=day,max_abs_arm_speed_m_s=float(np.max(abs(slopes))*C_M_S),
        laser_variance_ratio_without_filter=ratio(e,None),
        laser_variance_ratio={k:dict(free=ratio(e,h),**{LOCK:ratio(e,h,LOCK)}) for k,h in filters.items()},
        laser_variance_ratio_1s_delay=unit,delay_quadratic_scaling_error=float(quadratic),
        delay_for_one_percent_s={k:float(np.sqrt(RATIO/v)) for k,v in unit.items()},
        tap_by_tap_covariance_error=error)


def run(directory):
    started = time.perf_counter()
    paths = [directory/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j+1}.oem" for j in range(3)]
    native = NativeGeometry.from_esa_oem(paths,epoch_tcb=EPOCH,expected_sha256=HASHES)
    default = kaiser_filter(240.,1.1,2.9)
    filters = {"kaiser_240dB_centred":onboard(default,True),
               "kaiser_240dB_delay_left":onboard(default,False),
               "mean_1s_centred":onboard(np.full(16,1/16),True),
               "mean_10s_centred":onboard(np.full(160,1/160),True)}
    edge = np.array([.06])
    return dict(model="57-primitive clock-corrected TDI-2 AET, ESA CReMA 2.0, onboard FIR filters",
        limitations="in-band only: no decimation or aliasing; illustrative levels, exact ranging, constant beatnotes",
        laser_asd_hz=LASER_ASD_HZ,bins_mhz=[1e3*k/(SAMPLES*CADENCE) for k in BINS],
        filters={k:dict(taps=len(h.coefficients),interval_s=h.interval_s,advance_s=h.advance_s,
            group_delay_s=(len(h.coefficients)-1)/2*h.interval_s,
            gain_loss_at_60_mhz=float(1-abs(h.gain(edge)[0]))) for k,h in filters.items()},
        epochs=[epoch(day,native,filters) for day in DAYS],elapsed_s=time.perf_counter()-started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    print(json.dumps(run(parser.parse_args().orbit_directory),indent=2,allow_nan=False))
