# SPDX-License-Identifier: GPL-3.0-only
"""Effect of laser locking on the noise left by ranging errors, ESA CReMA orbits.

Same noise model, orbits and segment as ranging_error_pilot.py, whose lasers
run freely. Here five lasers follow the sixth through perfect loops, for the
36 combinations of the topologies N1..N6 and a primary laser. Locked lasers
copy the primary one and carry the readout, backlink and clock noise of their
loops. Beatnotes keep the synthetic values of the free case: they do not
follow a frequency plan. Finite loop gain and onboard filtering are absent.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import resource
import time

import numpy as np
from lisa_tdi.native_broadband import NativeGeometry
from lisa_tdi.retarded import TabulatedDelays
from lisa_tdi.spectral_secondary import (SPLIT_SIDEBAND_CHANNELS as P, LaserLocking, RangingError,
    split_carrier_model)
from finite_secondary_covariance_pilot import CADENCE, DAYS, FIRST
from moving_arm_laser_pilot import EPOCH, HASHES, LASER_ASD_HZ
from ranging_error_pilot import (BINS, CHECK_M, LASER, METRE, RATIO, SAMPLES, calibration,
    ranging_observation)
from split_carrier_pilot import BUDGET, MOSAS, quadrature, sideband_weights

NODES = 512
TOPOLOGIES = tuple(f"N{n}" for n in range(1,7))
# Large enough to bury the flexing residual, small enough to stay quadratic.
BIAS_M = 100.
REFERENCE = "N1-12"


class Epoch:
    def __init__(self,day,native,nodes=NODES):
        f,carrier = quadrature(nodes)
        self.f,self.weights = f,sideband_weights(f,carrier)
        times = (FIRST+np.arange(SAMPLES))*CADENCE
        # Locked lasers are followed up to five more light times back.
        grid = np.arange(-150.,times[-1]+40.,10.)
        raw = native.tabulate(day*86400.+grid)
        self.delays = TabulatedDelays(grid,raw.light_times_s,raw.light_time_rates)
        self.observation = ranging_observation(day)
        self.calibration = calibration(self.delays,times[0])

    def variances(self,mask,name=None,bias_m=None):
        cal = replace(self.calibration,locking=name and LaserLocking.standard(name),
            ranging=None if bias_m is None else RangingError(np.asarray(bias_m)*METRE))
        return np.diag(split_carrier_model(self.observation,self.delays,self.f,self.weights*mask,
            calibration=cal,primitive_channels=P,grid_zero_s=0.,generation=2,model_id="CReMA laser locking",
            spectral_measure_id="illustrative sideband levels",**BUDGET).covariance)

    def ratios(self,name,other):
        """(link, coordinate) laser variance over other noise, per square metre."""
        mask = LASER if name is None else free_lasers(name)
        return np.array([self.variances(mask,name,b) for b in BIAS_M*np.eye(6)])/other/BIAS_M**2


    def worst_pattern(self,name,other,single):
        """Largest laser variance over all bias patterns of 1 m rms per link.

        The variance is a quadratic form in the six biases; pairs of links
        give its cross terms, which vanish on average for independent biases.
        """
        mask = LASER if name is None else free_lasers(name)
        q = np.zeros((single.shape[1],6,6))
        q[:,range(6),range(6)] = single.T
        for i in range(6):
            for j in range(i):
                pair = self.variances(mask,name,BIAS_M*(np.eye(6)[i]+np.eye(6)[j]))/other/BIAS_M**2
                q[:,i,j] = q[:,j,i] = (pair-single[i]-single[j])/2
        value,vector = np.linalg.eigh(q)
        k = int(np.argmax(value[:,-1]))
        worst = 6*float(value[k,-1])
        # Verify the extrapolated pattern with a direct run.
        b = np.sqrt(6)*vector[k,:,-1]
        direct = float(self.variances(mask,name,BIAS_M*b)[k]/other[k]/BIAS_M**2)
        assert abs(direct/worst-1) < 1e-2
        return dict(laser_variance_ratio_1m_rms=worst,bias_rms_for_one_percent_m=float(np.sqrt(RATIO/worst)),
            coordinate=list(self.observation.row_labels[k]),pattern_12_21_13_31_23_32=b.tolist())


def free_lasers(name):
    """Perfect loops: only the lasers on a cavity keep their own noise."""
    locked = LaserLocking.standard(name).locked
    return np.array([p.startswith("laser") and p[-2:] not in locked for p in P])


def summary(ratio):
    worst = float(np.max(ratio.sum(0)))
    return dict(laser_variance_ratio_1m_rms=worst,smallest_bin_ratio_1m_rms=float(np.min(ratio.sum(0))),
        bias_rms_for_one_percent_m=float(np.sqrt(RATIO/worst)))


def run(directory):
    started = time.perf_counter()
    paths = [directory/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j+1}.oem" for j in range(3)]
    native = NativeGeometry.from_esa_oem(paths,epoch_tcb=EPOCH,expected_sha256=HASHES)
    first = Epoch(DAYS[0],native)
    other = first.variances(~LASER)
    ratio = {name:first.ratios(name,other) for name in
             (None,*(f"{t}-{m}" for t in TOPOLOGIES for m in MOSAS))}
    # Perfect ranging: TDI must cancel the locked lasers and their loop noise.
    change,floor = 0.,0.
    for topology in TOPOLOGIES:
        name = f"{topology}-12"
        change = max(change,float(np.max(abs(first.variances(~LASER,name)/other-1))))
        floor = max(floor,float(np.max(first.variances(free_lasers(name),name)/other)))
    assert change < 1e-6 and floor < 1e-6
    # Loop noise alone, with metre-scale ranging errors.
    fed = float(np.max(abs(first.variances(~LASER,REFERENCE,CHECK_M)/other-1)))
    fine = Epoch(DAYS[0],native,2*NODES)
    quadrature_error = float(np.max(abs(fine.ratios(REFERENCE,fine.variances(~LASER)).sum(0)/ratio[REFERENCE].sum(0)-1)))
    double = first.variances(free_lasers(REFERENCE),REFERENCE,2*BIAS_M*np.eye(6)[0])/other/(2*BIAS_M)**2
    quadratic = float(np.max(abs(double/ratio[REFERENCE][0]-1)))
    assert quadrature_error < 1e-3 and quadratic < 1e-3
    patterns = {name or "free":first.worst_pattern(name,other,ratio[name])
                for name in (None,*(f"{t}-12" for t in TOPOLOGIES))}
    epochs = {}
    for day in DAYS[1:]:
        e = Epoch(day,native)
        o = e.variances(~LASER)
        epochs[str(day)] = {k:summary(e.ratios(n,o)) for k,n in (("free",None),(REFERENCE,REFERENCE))}
    locked = {k:summary(v) for k,v in ratio.items() if k}
    limits = [v["bias_rms_for_one_percent_m"] for v in locked.values()]
    return dict(model="57-primitive clock-corrected TDI-2 AET, ESA CReMA 2.0, perfect laser locking",
        limitations="illustrative levels, beatnotes without a frequency plan, perfect loops, constant independent ranging biases, no filtering",
        laser_asd_hz=LASER_ASD_HZ,day=DAYS[0],bins_mhz=[1e3*k/(SAMPLES*CADENCE) for k in BINS],
        free_lasers=summary(ratio[None]),locked=locked,
        locked_bias_rms_for_one_percent_m=dict(min=min(limits),max=max(limits)),
        ratio_by_link={str(k):v.max(1).tolist() for k,v in ratio.items() if k in (None,REFERENCE)},
        worst_bias_pattern=patterns,
        other_epochs=epochs,perfect_ranging_other_noise_change=change,perfect_ranging_laser_variance_ratio=floor,
        check_pattern_m=CHECK_M.tolist(),check_pattern_other_noise_change=fed,
        quadrature_error=quadrature_error,quadratic_scaling_error=quadratic,
        elapsed_s=time.perf_counter()-started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    print(json.dumps(run(parser.parse_args().orbit_directory),indent=2,allow_nan=False))
