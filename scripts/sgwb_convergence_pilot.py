# SPDX-License-Identifier: GPL-3.0-only
"""Numerical convergence of isotropic SGWB draws along the CReMA orbit.

Without random scatter: sky quadrature, latent duration, latent cadence, and
the effect of arm and orbital motion on the finite-record CSD, at four
epochs. With random draws: a continuous record of 16 separate segments, its
averaging error, correlation between neighbouring segments, and memory.
Controlled f^-3 strain with sharp band edges, not a cosmological prediction.
"""
import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
from gw_constants import C_M_S
from gw_core.contracts import SampleAxis
from lisa_tdi.channel_basis import xyz_to_aet_matrix
from lisa_tdi.native_broadband import NativeGeometry
from lisa_tdi.sky_response import gauss_legendre_sky, isotropic_xyz_response
from lisa_tdi.stochastic_sky import FrozenSkyTransfer, IsotropicSkyDraws, MovingSkyProjector
from directional_response_pilot import model_from_directory
from moving_arm_laser_pilot import EPOCH, HASHES
from stochastic_sky_pilot import check_window_oracle, expected_boxcar_csd

DAYS = (0,91,182,273)
SEED = 20270201
SKIES,FINE_SKY = ((4,8),(6,12),(8,16),(12,24)),(24,48)
PROBE_HZ = (.004,.02,.04,.07)
# (observation, latent, latent lead time, band): short high band, long low band.
SETUPS = {"512 s, 4-70 mHz":(SampleAxis(.5,256),SampleAxis(4.,8192),900.,(.004,.07)),
          "5120 s, 0.3-6 mHz":(SampleAxis(.05,256),SampleAxis(.5,4096),1500.,(.0003,.006))}
CADENCES_HZ = (.5,1.,2.,4.)
DURATIONS_S = (2048,4096,8192,16384)
FINE_DURATION_S = 131072
SEGMENTS = 16
ROTATION = xyz_to_aet_matrix()


def strain(axis,band):
    f = np.fft.rfftfreq(axis.sample_count,1/axis.sample_rate_hz)
    active = (f>=band[0])&(f<=band[1])
    psd = np.zeros_like(f)
    psd[active] = 1e-40*(f[active]/.01)**-3
    return f,active,psd


def scaled(value,reference):
    d = np.sqrt(np.einsum("...aa->...a",reference).real)
    return abs(value-reference)/d[...,:,None]/d[...,None,:]


def summary(error):
    return dict(max=float(np.max(error)),rms=float(np.sqrt(np.mean(error**2))))


class Study:
    def __init__(self,directory,workers):
        self.workers = workers
        self.orbits = model_from_directory(directory)
        paths = [directory/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j+1}.oem" for j in range(3)]
        self.native = NativeGeometry.from_esa_oem(paths,epoch_tcb=EPOCH,expected_sha256=HASHES)

    def response(self,times,f,sky):
        r = isotropic_xyz_response(times,f,geometry=self.orbits,sky=sky,generation=2)
        return np.einsum("ax,tfxy,by->tfab",ROTATION,r,ROTATION,optimize=True)

    def transfer(self,f,sky,epoch):
        return FrozenSkyTransfer(f,geometry=self.native,epoch_s=float(epoch),sky=sky,generation=2,
                                 workers=self.workers,max_transfer_bytes=64*1024**2)

    def quadrature(self):
        times,f = np.array(DAYS)*86400.,np.array(PROBE_HZ)
        fine = self.response(times,f,gauss_legendre_sky(*FINE_SKY))
        return {f"{a}x{b}":np.max(scaled(self.response(times,f,gauss_legendre_sky(a,b)),fine),
                                 axis=(0,2,3)).tolist() for a,b in SKIES}

    def duration(self):
        """Expected 512 s CSD against a much longer latent record."""
        obs,_,_,band = SETUPS["512 s, 4-70 mHz"]
        sky = gauss_legendre_sky(4,8)
        def expected(seconds,smooth):
            axis = SampleAxis(.5,seconds//2)
            f,active,psd = strain(axis,band)
            if smooth:
                # Raised-cosine edges over 8 mHz instead of sharp cutoffs.
                x = np.clip(np.minimum(f-band[0],band[1]-f)/.008,0,1)
                psd = psd*np.sin(np.pi*x/2)**2
                active = psd>0
            csd = self.response([256.],f[active],sky)[0]*psd[active,None,None]
            return expected_boxcar_csd(f[active],csd,axis,obs)
        f = np.fft.rfftfreq(obs.sample_count,1/obs.sample_rate_hz)
        inside = (f>=band[0])&(f<=band[1])
        out = {}
        for name,smooth in (("sharp_edges",False),("smooth_edges",True)):
            fine = expected(FINE_DURATION_S,smooth)[inside]
            out[name] = {f"{seconds} s":summary(scaled(expected(seconds,smooth)[inside],fine))
                         for seconds in DURATIONS_S}
        return out

    def cadence(self):
        """Sampled Hermite strain path against its own exact harmonics."""
        obs,_,lead,band = SETUPS["512 s, 4-70 mHz"]
        sky = gauss_legendre_sky(4,8)
        out = {}
        for rate in CADENCES_HZ:
            axis = SampleAxis(rate,int(2048*rate))
            f,active,psd = strain(axis,band)
            draws = IsotropicSkyDraws(axis,-lead,psd,sky,SEED)
            path = MovingSkyProjector(draws,geometry=self.native,observation_axis=obs,observation_start_s=0.,
                                      generation=2,workers=self.workers,max_geometry_bytes=64*1024**2)
            c = np.stack([draws.draw_node(0,d)[active] for d in range(len(sky.k))],axis=1)*2/axis.sample_count
            exact = np.array([self.transfer(f[active],sky,t).project(
                c*np.exp(2j*np.pi*f[active]*(t+lead))[:,None,None]).sum(axis=0).real for t in path.times_s])
            x,y = path.draw_xyz(0)@ROTATION.T,exact@ROTATION.T
            out[f"{rate:g} Hz"] = np.sqrt(np.mean((x-y)**2,axis=0)/np.mean(y**2,axis=0)).tolist()
        return out

    def motion(self):
        """Exact moving expected CSD against the response frozen at mid-record."""
        sky = gauss_legendre_sky(4,8)
        out = {}
        for name,(obs,latent,lead,band) in SETUPS.items():
            f,active,psd = strain(latent,band)
            f = f[active]
            amplitude = np.sqrt(psd[active]*latent.sample_rate_hz/latent.sample_count)
            grid = np.fft.rfftfreq(obs.sample_count,1/obs.sample_rate_hz)
            t = np.arange(obs.sample_count)/obs.sample_rate_hz
            carrier = np.exp(2j*np.pi*t[:,None]*f)*amplitude
            inside = (grid>=band[0])&(grid<=band[1])
            outside = (grid>0)&(grid<obs.sample_rate_hz/2)&~inside
            rows = {}
            for day in DAYS:
                start = day*86400.
                middle = start+t[-1]/2
                csd = self.response([middle],f,sky)[0]*psd[active,None,None]
                frozen = expected_boxcar_csd(f,csd,latent,obs)
                transfers = [self.transfer(f,sky,start+x) for x in t]
                moving = np.zeros_like(frozen)
                for mode in range(2*len(sky.k)):
                    unit = np.zeros((len(f),len(sky.k),2),complex)
                    unit[:,mode//2,mode%2] = np.sqrt(sky.weights[mode//2]/(8*np.pi))
                    # The origin phase must follow the detector, so it is kept.
                    x = np.stack([q.project(unit) for q in transfers])@ROTATION.T*carrier[:,:,None]
                    for part in (x.real,x.imag):
                        y = np.fft.rfft(part,axis=0)
                        moving += np.einsum("kfa,kfb->kab",y,y.conj())*2/(obs.sample_rate_hz*len(t))
                error = scaled(moving,frozen)
                power = [np.einsum("kaa->a",v[outside]).real/np.einsum("kaa->a",v[inside]).real
                         for v in (moving,frozen)]
                speed = max(np.linalg.norm(o.state(np.array([middle]))[1][0]) for o in self.orbits.spacecraft)
                rows[f"day {day}"] = dict(in_band=summary(error[inside]),out_of_band=summary(error[outside]),
                    out_of_band_power_fraction_moving_AET=power[0].tolist(),
                    out_of_band_power_fraction_frozen_AET=power[1].tolist(),
                    max_doppler_shift_over_bin=float(speed/C_M_S*band[1]*t[-1]))
            out[name] = rows
        return out

    def record(self,realizations):
        """Continuous record cut into separate boxcar segments."""
        obs,_,lead,band = SETUPS["512 s, 4-70 mHz"]
        n = obs.sample_count
        latent = SampleAxis(4.,65536)
        axis = SampleAxis(obs.sample_rate_hz,SEGMENTS*n)
        f,active,psd = strain(latent,band)
        sky = gauss_legendre_sky(4,8)
        draws = IsotropicSkyDraws(latent,-lead,psd,sky,SEED+1)
        path = MovingSkyProjector(draws,geometry=self.native,observation_axis=axis,observation_start_s=0.,
                                  generation=2,workers=self.workers,max_geometry_bytes=64*1024**2)
        csd = self.response([path.times_s[-1]/2],f[active],sky)[0]*psd[active,None,None]
        grid = np.fft.rfftfreq(n,1/obs.sample_rate_hz)
        use = (grid>=band[0])&(grid<=band[1])
        model = expected_boxcar_csd(f[active],csd,latent,obs)[use]
        scale = np.sqrt(2/(obs.sample_rate_hz*n))
        records = np.array([(path.draw_xyz(r)@ROTATION.T).reshape(SEGMENTS,n,3) for r in range(realizations)])
        x = np.fft.rfft(records,axis=2)[:,:,use]*scale
        averaging = {}
        for count in (1,4,SEGMENTS):
            groups = x[:,:count]
            p = np.einsum("rska,rskb->rkab",groups,groups.conj())/count
            averaging[f"{count} segments"] = float(np.sqrt(np.mean(scaled(p,model[None])**2))*np.sqrt(count))
        pairs = realizations*(SEGMENTS-1)
        hann = .5-.5*np.cos(2*np.pi*np.arange(n)/n)
        coherence = {}
        for name,window in (("boxcar",np.ones(n)),("hann",hann)):
            y = np.fft.rfft(records*window[:,None],axis=2)[:,:,use]
            auto = np.mean(abs(y)**2,axis=(0,1))
            near = abs(np.sum(y[:,1:]*y[:,:-1].conj(),axis=(0,1))/pairs/auto)
            coherence[name] = np.sqrt(np.mean(near**2,axis=0)).tolist()
        return dict(segments=SEGMENTS,realizations=realizations,
            rms_error_times_sqrt_segments=averaging,
            neighbour_segment_coherence_AET=coherence,
            coherence_if_independent=float(1/np.sqrt(pairs)),
            geometry_bytes=path.geometry_bytes,geometry_bytes_per_sample=path.geometry_bytes/axis.sample_count)


def run(directory,realizations,workers):
    started = time.perf_counter()
    check_window_oracle()
    study = Study(directory,workers)
    out = dict(source="ESA CReMA 2.0 MIDA -20 deg",source_sha256=list(HASHES),epoch_tcb=EPOCH,days=list(DAYS))
    for name,step in (("sky_quadrature_max_scaled_error",study.quadrature),
                      ("latent_duration_scaled_error",study.duration),
                      ("latent_cadence_relative_rms_AET",study.cadence),
                      ("motion",study.motion),("long_record",lambda:study.record(realizations))):
        before = time.perf_counter()
        out[name] = step()
        out[f"{name}_s"] = time.perf_counter()-before
    assert max(out["sky_quadrature_max_scaled_error"]["8x16"])<1e-6
    assert max(out["latent_cadence_relative_rms_AET"]["4 Hz"])<1e-6
    assert all(v["in_band"]["max"]<2e-3 for rows in out["motion"].values() for v in rows.values())
    assert all(.8<v<1.25 for v in out["long_record"]["rms_error_times_sqrt_segments"].values())
    out["probe_hz"] = list(PROBE_HZ)
    out["runtime_s"] = time.perf_counter()-started
    out["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    parser.add_argument("--realizations",type=int,default=8)
    parser.add_argument("--workers",type=int,default=4)
    a = parser.parse_args()
    print(json.dumps(run(a.orbit_directory,a.realizations,a.workers),indent=2))
