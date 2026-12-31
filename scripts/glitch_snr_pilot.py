# SPDX-License-Identifier: GPL-3.0-only
"""Glitch signal-to-noise ratio and noise-level bias, ESA CReMA orbits.

One glitch of LISA-Noise in the middle of one Hann segment of clock-corrected
TDI-2 AET. The covariance is the exact one of the 57-primitive noise model of
split_carrier_pilot.py with free-running lasers. Levels, durations and
amplitudes are illustrative: no measured glitch catalogue is used.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import resource
import time

import numpy as np
from gw_core.contracts import SampleAxis
from gw_core.periodogram import Observable
from gw_core.spectral_provenance import EmpiricalSampling
from gw_core.stationary_fourier import FourierGeometry
from gw_core.time_varying_fourier import TimeVaryingFourierContract, observe_time_varying_fourier
from lisa_tdi.deterministic import tdi_signal
from lisa_tdi.native_broadband import NativeGeometry
from lisa_tdi.retarded import TabulatedDelays
from lisa_tdi.spectral_secondary import SPLIT_SIDEBAND_CHANNELS as P, split_carrier_model
from lisa_tdi.transient_bias import WhitenedCovariance
from finite_secondary_covariance_pilot import DAYS
from glitch_pilot import ONSET_S, RANGING, SHAPES_S, glitches
from moving_arm_laser_pilot import EPOCH, HASHES
from ranging_error_pilot import calibration
from split_carrier_pilot import MOSAS, quadrature, sideband_weights

CADENCE_S,SAMPLES,NODES,OVERSAMPLE = 2.,500,512,8
EPOCH_DAYS = (DAYS[0],DAYS[2])
# T is also left out: its noise below 5 mHz is the least known.
CHANNEL_SETS = ("AET","AE")
BAND_HZ = (1e-4,.1)
TOP_HZ = .08
UNIT = {"test mass, 1 pm/s":"pm/s","sci readout, 1 pm":"pm","ref readout, 1 pm":"pm",
    "tmi readout, 1 pm":"pm","laser, 1 MHz":"MHz"}
PREFIX = np.array([p.rsplit("_",1)[0] for p in P])
LEVELS = {"test mass":PREFIX == "tm","readout":np.char.startswith(PREFIX,"oms")}
BUDGET = dict(max_working_bytes=1_000_000_000,max_terms=100_000_000_000)


class Segment:
    """Covariances and glitch coordinates of one segment around one epoch."""

    def __init__(self,day,native,cadence=CADENCE_S,samples=SAMPLES,nodes=NODES,oversample=OVERSAMPLE):
        self.cadence,self.samples,self.oversample = cadence,samples,oversample
        span = cadence*samples
        # The glitch starts at ONSET_S on the table's axis, near the middle.
        self.first = round((ONSET_S-span/2)/cadence)
        grid = np.arange(self.first*cadence-150.,self.first*cadence+span+40.,10.)
        raw = native.tabulate(day*86400.+grid)
        self.delays = TabulatedDelays(grid,raw.light_times_s,raw.light_time_rates)
        sampling = EmpiricalSampling(SampleAxis(1/cadence,samples),samples,0,1,0,"hann",True)
        bins = tuple(range(1,round(TOP_HZ*span)+1))
        self.observation = TimeVaryingFourierContract(FourierGeometry(sampling,bins),("A","E","T"),
            Observable.FRACTIONAL_FREQUENCY,tuple(f"{c}-FF-glitch" for c in "AET"),
            f"ESA-CReMA-TCB-{EPOCH}+{day}d",self.first,"zero-mean Gaussian noise without glitch")
        self.calibration = calibration(self.delays,ONSET_S)
        f,carrier = quadrature(nodes,BAND_HZ)
        self.f,self.weights = f,sideband_weights(f,carrier)

    def covariance(self,cal,mask=1.):
        return split_carrier_model(self.observation,self.delays,self.f,self.weights*mask,calibration=cal,
            primitive_channels=P,grid_zero_s=0.,generation=2,model_id="CReMA glitch noise",
            spectral_measure_id="illustrative sideband levels",**BUDGET).covariance

    def coordinates(self,glitch,cal):
        """Coordinates of the glitch as if ideally filtered before sampling.

        A fast glitch would fold at the noise cadence. The same segment is
        sampled more finely; unit-norm windows then scale by sqrt(OVERSAMPLE).
        """
        n,m = self.samples*self.oversample,self.oversample
        x = tdi_signal({glitch.primitive:glitch},self.delays,cal,start_s=self.first*self.cadence,
            cadence_s=self.cadence/m,count=n,max_paths=20_000_000)
        g = self.observation.geometry
        fine = replace(self.observation,geometry=FourierGeometry(EmpiricalSampling(
            SampleAxis(m/self.cadence,n),n,0,1,0,"hann",True),g.bins),first_sample_index=self.first*m)
        return observe_time_varying_fourier(x,fine,max_working_bytes=1_000_000_000,
            max_terms=20_000_000_000).coefficients/np.sqrt(m)

    def rows(self,channels):
        return np.array([r[1] in channels for r in self.observation.row_labels])

    def snrs(self,cal):
        """Coordinates, and SNR by channel set, shape, kind and MOSA."""
        c = self.covariance(cal)
        h = {s:{k:np.array([self.coordinates(make(m),cal) for m in MOSAS]) for k,make in glitches(*t).items()}
             for s,t in SHAPES_S.items()}
        white = {a:WhitenedCovariance(c[np.ix_(self.rows(a),self.rows(a))]) for a in CHANNEL_SETS}
        return white,h,{a:{s:{k:[w.snr(x) for x in v[:,self.rows(a)]] for k,v in kinds.items()} for s,kinds in h.items()}
            for a,w in white.items()}


def epoch(day,native):
    s = Segment(day,native)
    result = {}
    for name,cal in (("exact ranging",s.calibration),("1 m ranging errors",replace(s.calibration,ranging=RANGING))):
        white,h,snr = s.snrs(cal)
        parts = [s.covariance(cal,mask) for mask in LEVELS.values()]
        result[name] = {}
        for a,w in white.items():
            keep = s.rows(a)
            out = result[name][a] = {}
            for shape,kinds in snr[a].items():
                out[shape] = {}
                for kind,values in kinds.items():
                    i = int(np.argmax(values))
                    bias = w.noise_level_bias(h[shape][kind][i][keep],[p[np.ix_(keep,keep)] for p in parts])
                    out[shape][kind] = dict(unit=UNIT[kind],snr_per_unit=dict(zip(MOSAS,values)),
                        amplitude_for_snr_1=1/values[i],
                        amplitude_for_one_sigma_level_bias={k:float(1/np.sqrt(abs(r))) for k,r in zip(LEVELS,bias.ratio)},
                        level_bias_sign={k:int(np.sign(r)) for k,r in zip(LEVELS,bias.ratio)})
            out["level_relative_sigma"] = dict(zip(LEVELS,bias.sigma.tolist()))
    return dict(day=day,coordinates=s.observation.dimension,cases=result)


def convergence(native):
    """Largest relative change of the largest SNR, exact ranging, first epoch."""
    base = Segment(EPOCH_DAYS[0],native)
    ref = base.snrs(base.calibration)[2]
    out = {}
    for name,options in (("twice the frequency nodes",dict(nodes=2*NODES)),
            ("half the cadence, twice the oversampling",dict(cadence=CADENCE_S/2,samples=2*SAMPLES,oversample=2*OVERSAMPLE)),
            ("1500 s segment",dict(samples=3*SAMPLES//2))):
        s = Segment(EPOCH_DAYS[0],native,**options)
        new = s.snrs(s.calibration)[2]
        out[name] = {a:{k:max(abs(max(new[a][t][k])/max(ref[a][t][k])-1) for t in SHAPES_S) for k in UNIT}
            for a in CHANNEL_SETS}
    return out


def run(directory):
    started = time.perf_counter()
    paths = [directory/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j+1}.oem" for j in range(3)]
    native = NativeGeometry.from_esa_oem(paths,epoch_tcb=EPOCH,expected_sha256=HASHES)
    epochs = [epoch(day,native) for day in EPOCH_DAYS]
    return dict(model="TDI-2 AET, ESA CReMA 2.0, one glitch in one Hann segment, exact finite covariance",
        limitations="illustrative noise levels and shapes, no catalogue, no filter, known arrival time and shape",
        cadence_s=CADENCE_S,samples=SAMPLES,top_frequency_hz=TOP_HZ,rise_decay_s=SHAPES_S,
        relative_snr_change=convergence(native),epochs=epochs,elapsed_s=time.perf_counter()-started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    print(json.dumps(run(parser.parse_args().orbit_directory),indent=2,allow_nan=False))
