# SPDX-License-Identifier: GPL-3.0-only
"""A/E/T response and full CSD along one year of CReMA orbit (TDI-05.2).

For records of 8192 s at 13 epochs, keeps three things apart: the theoretical
CSD, one periodogram, and the Welch average of the same record. Also measures
sky quadrature, response interpolation in frequency and epoch, time and memory.
Isotropic f^-3 strain without instrument noise, not a cosmological prediction.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from gw_constants import C_M_S
from gw_core.contracts import SampleAxis
from gw_core.spectral_provenance import EmpiricalSampling
from gw_core.welch_statistics import white_gaussian_welch_moments
from lisa_tdi.channel_basis import xyz_to_aet_matrix
from lisa_tdi.native_broadband import NativeGeometry
from lisa_tdi.native_sky import isotropic_xyz_response_native
from lisa_tdi.segment_spectra import empirical_records, expected_estimate, theory_record, whitened
from lisa_tdi.sky_response import gauss_legendre_sky, isotropic_xyz_response
from lisa_tdi.stochastic_sky import IsotropicSkyDraws, MovingSkyProjector
from directional_response_pilot import model_from_directory
from moving_arm_laser_pilot import EPOCH, HASHES

DAY = 86400.
DAYS = tuple(range(0,337,28))
SKY,FINE_SKY = (6,12),(24,48)
SKIES = ((4,8),(6,12),(8,16),(12,24))
RECORD = SampleAxis(.5,4096)
SEGMENT = 512
LATENT,LEAD = SampleAxis(4.,65536),900.
SOURCE_BAND,BAND = (.003,.072),(.004,.07)
NULL_WIDTH_HZ = .001
SEED = 20270101
PROBE_HZ = (.004,.01,.02,.04,.05,.068)
PAIRS = {"AE":(0,1),"AT":(0,2),"ET":(1,2)}
ROTATION = xyz_to_aet_matrix()


def status(key):
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(key):
            return int(line.split()[1])
    raise RuntimeError("process memory not available")


def measured(step):
    """Result, wall time and peak memory of one step alone (Linux)."""
    Path("/proc/self/clear_refs").write_text("5")
    before,started = status("VmRSS"),time.perf_counter()
    value = step()
    return value,dict(wall_s=time.perf_counter()-started,peak_rss_kib=status("VmHWM"),start_rss_kib=before)


def autos(c):
    return np.einsum("...aa->...a",c).real


def scaled(value,reference):
    d = np.sqrt(autos(reference))
    return abs(value-reference)/d[...,:,None]/d[...,None,:]


def lagrange(x,nodes,values):
    """Four-point interpolation of values[node,...] on a uniform grid."""
    step = nodes[1]-nodes[0]
    first = np.clip(np.floor((x-nodes[0])/step).astype(int)-1,0,len(nodes)-4)
    u = (x-nodes[first])/step
    out = 0
    for a in range(4):
        weight = np.prod([(u-b)/(a-b) for b in range(4) if b!=a],axis=0)
        out = out+weight.reshape((-1,)+(1,)*(values.ndim-1))*values[first+a]
    return out


class Study:
    def __init__(self,directory,workers):
        self.workers = workers
        self.orbits = model_from_directory(directory)
        paths = [directory/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j+1}.oem" for j in range(3)]
        self.native = NativeGeometry.from_esa_oem(paths,epoch_tcb=EPOCH,expected_sha256=HASHES)
        f = np.fft.rfftfreq(LATENT.sample_count,1/LATENT.sample_rate_hz)
        self.active = (f>=SOURCE_BAND[0])&(f<=SOURCE_BAND[1])
        self.psd = np.zeros_like(f)
        self.psd[self.active] = 1e-40*(f[self.active]/.01)**-3
        self.f = f[self.active]
        self.sky = gauss_legendre_sky(*SKY)
        n,step = RECORD.sample_count,SEGMENT//2
        self.single = EmpiricalSampling(RECORD,n,0,1,0,"boxcar",False)
        self.average = EmpiricalSampling(RECORD,SEGMENT,step,1+(n-SEGMENT)//step,0,"hann",False)
        self.duration = n/RECORD.sample_rate_hz
        light = np.mean([self.native.at(link,np.array(DAYS)*DAY)[0] for link in ("12","23","31")])
        self.nulls = np.arange(1,4)/(4*light)

    def near_null(self,f):
        return np.min(abs(np.asarray(f)[:,None]-self.nulls),axis=1)<NULL_WIDTH_HZ

    def response(self,times,f,sky=None,workers=None):
        r = isotropic_xyz_response_native(times,f,geometry=self.orbits,sky=sky or self.sky,generation=2,
                                          workers=workers or self.workers)
        return np.einsum("ax,tfxy,by->tfab",ROTATION,r,ROTATION,optimize=True)

    def split(self,error,f):
        """Largest error away from and close to the TDI zeros."""
        null = self.near_null(f)
        return dict(away=float(error[...,~null,:,:].max()),near_zeros=float(error[...,null,:,:].max()))

    def quadrature(self):
        t = np.array(DAYS)*DAY
        f = np.unique(np.concatenate((np.linspace(.001,.1,100),self.nulls)))
        fine = self.response(t,f,gauss_legendre_sky(*FINE_SKY))
        out = {}
        for a,b in SKIES:
            error = scaled(self.response(t,f,gauss_legendre_sky(a,b)),fine)
            out[f"{a}x{b}"] = {f"{lo*1e3:g}-{hi*1e3:g} mHz":self.split(error[:,(f>=lo)&(f<=hi)],f[(f>=lo)&(f<=hi)])
                               for lo,hi in ((.001,.0701),(.0701,.1001))}
        return out

    def interpolation(self):
        rng = np.random.default_rng(SEED)
        x = np.sort(rng.uniform(*BAND,400))
        t = np.array([100*DAY])
        exact = self.response(t,x)[0]
        frequency = {}
        for step in (.00025,.0005,.001,.002):
            nodes = np.arange(.002,.074+step,step)
            frequency[f"{step*1e3:g} mHz"] = self.split(
                scaled(lagrange(x,nodes,self.response(t,nodes)[0]),exact),x)
        f = np.unique(np.concatenate((np.linspace(*BAND,67),self.nulls[:2])))
        epochs = np.sort(rng.uniform(0,336,60))*DAY
        exact = self.response(epochs,f)
        epoch = {}
        for days in (3.5,7,14,28):
            nodes = np.arange(0,336+days/2,days)*DAY
            epoch[f"{days:g} days"] = self.split(scaled(lagrange(epochs,nodes,self.response(nodes,f)),exact),f)
        return dict(frequency_step=frequency,epoch_step=epoch)

    def backends(self):
        t = np.array(DAYS)*DAY
        f = np.linspace(*BAND,512)
        cost,values = {},{}
        for name,step in (("python",lambda:np.einsum("ax,tfxy,by->tfab",ROTATION,isotropic_xyz_response(
                              t,f,geometry=self.orbits,sky=self.sky,generation=2),ROTATION,optimize=True)),
                          ("native_1_worker",lambda:self.response(t,f,workers=1)),
                          (f"native_{self.workers}_workers",lambda:self.response(t,f))):
            values[name],cost[name] = measured(step)
        reference = values.pop("python")
        return dict(epochs=len(t),frequencies=len(f),sky_nodes=len(self.sky.k),cost=cost,
                    max_scaled_difference=float(max(scaled(v,reference).max() for v in values.values())),
                    max_difference_over_strongest_entry=float(max(abs(v-reference).max() for v in values.values())
                                                              /abs(reference).max()))

    def along_orbit(self):
        """Theory only: how the CSD changes over the year and within one record."""
        start = np.array(DAYS)*DAY
        middle = self.response(start+self.duration/2,self.f)
        use = (self.f>=BAND[0])&(self.f<=BAND[1])
        null = self.near_null(self.f)
        mean = middle.mean(axis=0)
        change = abs(autos(middle)/autos(mean)-1)
        d = np.sqrt(autos(middle))
        coherence = middle/d[...,:,None]/d[...,None,:]
        out = dict(auto_change_over_year_AET={}, coherence={})
        probe = [int(np.argmin(abs(self.f-x))) for x in PROBE_HZ]
        out["coherence_largest_over_year"] = dict(frequency_hz=self.f[probe].tolist(),
            **{p:abs(coherence[:,probe,i,j]).max(axis=0).tolist() for p,(i,j) in PAIRS.items()})
        for name,sel in (("away",use&~null),("near_zeros",use&null)):
            out["auto_change_over_year_AET"][name] = change[:,sel].max(axis=(0,1)).tolist()
            out["coherence"][name] = {p:dict(max=float(abs(coherence[:,sel,i,j]).max()),
                max_imaginary=float(abs(coherence[:,sel,i,j].imag).max())) for p,(i,j) in PAIRS.items()}
        centres = (np.arange(self.average.segment_count)*(SEGMENT//2)+SEGMENT/2)/RECORD.sample_rate_hz
        self.segments = np.stack([self.response(s+centres,self.f) for s in start])
        self.middle = middle
        out["welch_segment_mean_vs_mid_record"] = self.split(
            scaled(self.segments.mean(axis=1),middle)[:,use],self.f[use])
        speed = max(np.linalg.norm(o.state(start)[1],axis=1).max() for o in self.orbits.spacecraft)
        out["max_doppler_shift_over_bin"] = {
            "periodogram":float(speed/C_M_S*BAND[1]*self.duration),
            "welch":float(speed/C_M_S*BAND[1]*SEGMENT/RECORD.sample_rate_hz)}
        return out

    def bias(self):
        """Expected estimators against the theory at the same frequencies."""
        density = self.psd[self.active][:,None,None]
        self.expected,out = {},{}
        for name,sampling in (("periodogram",self.single),("welch",self.average)):
            grid = np.fft.rfftfreq(sampling.segment_samples,1/RECORD.sample_rate_hz)
            use = (grid>=BAND[0])&(grid<=BAND[1])
            f = grid[use]
            level = (1e-40*(f/.01)**-3)[:,None,None]
            values,differences = [],[]
            for k,day in enumerate(DAYS):
                csd = self.segments[k] if name=="welch" else self.middle[k]
                values.append(expected_estimate(self.f,csd*density,source_axis=LATENT,sampling=sampling)[use])
                theory = self.response([day*DAY+self.duration/2],f)[0]*level
                differences.append(scaled(values[-1],theory))
            self.expected[name] = (use,np.array(values))
            e = np.array(differences)
            null = self.near_null(f)
            bias = np.einsum("kfaa->kfa",e)
            distance = np.min(abs(f[:,None]-self.nulls),axis=1)
            out[name] = dict(bins=int(use.sum()),
                fraction_of_bins_auto_error_above_10_percent_AET=np.mean(bias>.1,axis=(0,1)).tolist(),
                max_auto_error_AET_by_distance_to_zero={f"{lo*1e3:g} mHz or more":
                    bias[:,distance>=lo].max(axis=(0,1)).tolist() for lo in (0,.001,.002,.004)},
                             median_auto_away_AET=np.median(bias[:,~null],axis=(0,1)).tolist())
        return out

    def records(self,realizations):
        """Random records, whitened by what each estimator should give."""
        rows = {name:[] for name in self.expected}
        raw = {name:[] for name in self.expected}
        meta = dict(analysis_band_hz=BAND,calibration_id="fractional frequency, TDI-2, no noise",
                    source_sha256=HASHES)
        provenance = None
        geometry_bytes = 0
        for k,day in enumerate(DAYS):
            start = day*DAY
            latent = IsotropicSkyDraws(LATENT,start-LEAD,self.psd,self.sky,SEED+k)
            path = MovingSkyProjector(latent,geometry=self.native,observation_axis=RECORD,observation_start_s=start,
                                      generation=2,workers=self.workers,max_geometry_bytes=64*1024**2)
            geometry_bytes = path.geometry_bytes
            for r in range(realizations):
                aet = path.draw_xyz(r,workers=self.workers)@ROTATION.T
                found = empirical_records(aet,RECORD,segment_samples=SEGMENT,source_id=f"day {day}, draw {r}",**meta)
                for (name,(use,expected)),record in zip(self.expected.items(),found):
                    p = record.spectrum.values[use]
                    rows[name].append(whitened(p,expected[k]))
                    raw[name].append(p)
                if provenance is None:
                    theory = theory_record(self.f,self.middle[k]*self.psd[self.active][:,None,None],
                                           source_id=f"day {day}, mid-record response",**meta)
                    provenance = [json.loads(x.provenance.to_json()) for x in (theory,)+found]
        out = dict(records=len(DAYS)*realizations,geometry_cache_bytes=geometry_bytes,provenance=provenance)
        for name,sampling in (("periodogram",self.single),("welch",self.average)):
            w = np.array(rows[name])
            use,_ = self.expected[name]
            diagonal = autos(w)
            # One number per record: bins of one record are not all independent.
            per_record = w.mean(axis=1)
            error = per_record.std(axis=0,ddof=1)/np.sqrt(len(w))
            offset = per_record.mean(axis=0)-np.eye(3)
            middle = np.flatnonzero(use)[use.sum()//2]
            dof = white_gaussian_welch_moments(sampling,(int(middle),),white_gaussian_assumption_id="flat within one window",
                max_working_bytes=2**26,max_dft_terms=10**9).equivalent_dof[0]
            out[name] = dict(mean_whitened_minus_identity_abs=abs(offset).tolist(),
                standard_error=abs(error).tolist(),max_offset_over_error=float((abs(offset)/error).max()),
                relative_scatter_per_bin_AET=diagonal.std(axis=(0,1)).tolist(),
                predicted_scatter_per_bin=float(np.sqrt(2/dof)),equivalent_dof=float(dof))
        return out


def run(directory,realizations,workers):
    started = time.perf_counter()
    study = Study(directory,workers)
    out = dict(source="ESA CReMA 2.0 MIDA -20 deg",source_sha256=list(HASHES),epoch_tcb=EPOCH,days=list(DAYS),
               tdi_generation=2,record_s=study.duration,welch_segment_s=SEGMENT/RECORD.sample_rate_hz,
               welch_segments=study.average.segment_count,band_hz=list(BAND),sky_nodes=list(SKY),
               tdi_zeros_hz=study.nulls.tolist(),near_zero_half_width_hz=NULL_WIDTH_HZ,workers=workers)
    cost = {}
    for name,step in (("sky_quadrature",study.quadrature),("interpolation",study.interpolation),
                      ("along_orbit",study.along_orbit),("estimator_bias",study.bias),
                      ("random_records",lambda:study.records(realizations)),("backends",study.backends)):
        out[name],cost[name] = measured(step)
    out["cost"] = cost
    assert out["sky_quadrature"]["6x12"]["1-70.1 mHz"]["away"]<1e-4
    # T is 1e-7 of A at 4 mHz on some days: rounding of A is then 1e-9 of T.
    assert out["backends"]["max_scaled_difference"]<1e-7
    assert out["backends"]["max_difference_over_strongest_entry"]<1e-13
    for name in ("periodogram","welch"):
        found = out["random_records"][name]
        assert found["max_offset_over_error"]<5
        assert all(abs(x/found["predicted_scatter_per_bin"]-1)<.2 for x in found["relative_scatter_per_bin_AET"])
    out["runtime_s"] = time.perf_counter()-started
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    parser.add_argument("--realizations",type=int,default=4)
    parser.add_argument("--workers",type=int,default=4)
    a = parser.parse_args()
    print(json.dumps(run(a.orbit_directory,a.realizations,a.workers),indent=2))
