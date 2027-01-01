# SPDX-License-Identifier: GPL-3.0-only
"""Random ranging noise multiplying laser noise and beatnotes, ESA CReMA orbits.

Same noise model, orbits, segment and bins as ranging_error_pilot.py. Ranging
noise is white, 3 ns/sqrt(Hz) per link, the LISA Instrument 2.3.0 default, up
to the 2 Hz Nyquist frequency of 4 Hz telemetry or to a lower smoothing
frequency. Laser noise crosses the default onboard filter. Light times are
frozen at each epoch. Levels are illustrative, NOT a mission calibration.
"""
import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
from gw_constants import C_M_S
from lisa_tdi.native_broadband import NativeGeometry
from lisa_tdi.optical_links import LINKS
from lisa_tdi.native_ranging_noise import ranging_laser_csd_native
from lisa_tdi.ranging_noise import ranging_beatnote_csd, ranging_laser_csd
from lisa_tdi.spectral_secondary import LaserLocking
from finite_secondary_covariance_pilot import CADENCE, DAYS, FIRST, direct_fourier
from laser_locking_pilot import Epoch
from moving_arm_laser_pilot import CARRIER_HZ, EPOCH, HASHES, LASER_ASD_HZ
from onboard_filter_pilot import LOCK, kaiser_filter, onboard
from ranging_error_pilot import BINS, LASER, RATIO, SAMPLES

ASD_S = 3e-9
NYQUIST_HZ = 2.
NODES = 4000
SMOOTHING_HZ = (2.,.1,.01)
FILTER = onboard(kaiser_filter(240.,1.1,2.9),True)


def laser_psd(f):
    return (LASER_ASD_HZ/CARRIER_HZ)**2*abs(FILTER.gain(f))**2


def ranging_psd(cutoff):
    return lambda f:ASD_S**2*(f <= cutoff)


def variances(e,csd):
    """Diagonal covariance of the Fourier coordinates of a stationary CSD."""
    a = direct_fourier(e.observation).reshape(-1,SAMPLES,3)
    times = (FIRST+np.arange(SAMPLES))*CADENCE
    h = np.einsum("itc,ft->fic",a,np.exp(2j*np.pi*e.f[:,None]*times))
    return np.einsum("fic,fcd,fid->i",h,csd,h.conj()).real*(e.f[1]-e.f[0])


def by_bin(e,ratio):
    labels = e.observation.row_labels
    return [float(max(v for v,r in zip(ratio,labels) if r[2] == k)) for k in BINS]


def epoch(day,native):
    e = Epoch(day,native)
    tau = np.array([e.delays.at(l,np.array([FIRST*CADENCE]))[0][0] for l in LINKS])
    other = e.variances(~LASER)
    options = dict(nyquist_hz=NYQUIST_HZ)

    def ratio(cutoff,name=None,nodes=NODES):
        csd = ranging_laser_csd_native(e.f,tau,ranging_psd(cutoff),laser_psd,nodes=nodes,
            locking=name and LaserLocking.standard(name),workers=4,**options)
        return variances(e,csd)/other
    laser = {}
    for cutoff in SMOOTHING_HZ:
        free,locked = ratio(cutoff),ratio(cutoff,LOCK)
        rms = ASD_S*np.sqrt(cutoff)*C_M_S
        laser[f"{cutoff:g}_Hz"] = dict(ranging_rms_m=float(rms),free=by_bin(e,free),**{LOCK:by_bin(e,locked)},
            rms_for_one_percent_m={k:float(rms*np.sqrt(RATIO/v.max())) for k,v in (("free",free),(LOCK,locked))})
    convergence = {f"{c:g}_Hz":float(np.max(abs(ratio(c)/ratio(c,nodes=2*NODES)-1))) for c in (2.,.01)}
    assert max(convergence.values()) < 3e-2
    native,reference = (fn(e.f,tau,ranging_psd(2.),laser_psd,nodes=NODES,locking=LaserLocking.standard(LOCK),**options)
                        for fn in (ranging_laser_csd_native,ranging_laser_csd))
    sd = np.sqrt(np.einsum("fii->fi",reference).real)
    difference = float(np.max(abs(native-reference)/sd[:,:,None]/sd[:,None]))
    assert difference < 1e-9
    beatnotes = variances(e,ranging_beatnote_csd(e.f,tau,ranging_psd(2.),e.calibration.clock_gains[:18]))/other
    return dict(day=day,light_times_s=tau.tolist(),laser_variance_ratio=laser,node_change_when_doubled=convergence,
        native_python_difference=difference,
        beatnote_variance_ratio=by_bin(e,beatnotes),
        beatnote_asd_for_one_percent_m=float(ASD_S*C_M_S*np.sqrt(RATIO/beatnotes.max())))


def run(directory):
    started = time.perf_counter()
    paths = [directory/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j+1}.oem" for j in range(3)]
    native = NativeGeometry.from_esa_oem(paths,epoch_tcb=EPOCH,expected_sha256=HASHES)
    epochs = [epoch(day,native) for day in DAYS]
    limits = [v for e in epochs for x in e["laser_variance_ratio"].values() for v in x["rms_for_one_percent_m"].values()]
    return dict(model="TDI-2 AET, ESA CReMA 2.0, white ranging noise times laser noise or constant beatnotes",
        limitations="illustrative levels, synthetic beatnotes up to 22 MHz, frozen arms, first order in ranging noise, independent links",
        ranging_asd_m=ASD_S*C_M_S,laser_asd_hz=LASER_ASD_HZ,nyquist_hz=NYQUIST_HZ,
        bins_mhz=[1e3*k/(SAMPLES*CADENCE) for k in BINS],
        rms_for_one_percent_m=dict(min=min(limits),max=max(limits)),
        beatnote_asd_for_one_percent_m=min(e["beatnote_asd_for_one_percent_m"] for e in epochs),
        epochs=epochs,elapsed_s=time.perf_counter()-started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    print(json.dumps(run(parser.parse_args().orbit_directory),indent=2,allow_nan=False))
