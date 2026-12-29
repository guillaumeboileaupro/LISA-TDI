# SPDX-License-Identifier: GPL-3.0-only
"""Small bounded laser-only TDI experiment using external ESA CReMA 2.0 orbits.

Download the three ordinary (not no_ovrs, step_1hour or step_1min) OEMs
from https://github.com/esa/lisa-orbit-files/tree/main/crema_2p0/tcb_time_scale/mida-20deg
to a local directory. Checksums pin the exact inputs; they are not stored
in this repository. Geometric light times in SUN/EME2000, rather than a
relativistic SSB light-time model. Three independent band-limited Gaussian
laser frequency fluctuations, no optical or proof-mass noise, no clock noise.
"""
import argparse
import json
from pathlib import Path
import time
import resource

import numpy as np
from gw_constants import C_M_S, LISA_NOMINAL_LASER_WAVELENGTH_M

from lisa_tdi.ephemeris import GeometricDelays, read_esa_oem
from lisa_tdi.michelson import Measurement, michelson_paths, michelson_xyz, path_links
from lisa_tdi.optical_links import LINKS
from lisa_tdi.retarded import retarded_chain

HASHES = (
    "59a662a2a57fffdac10f339417b3d437d1f1c46a2af7cab75dffd699a28096cb",
    "3e3ddabe5b27e233095136846bd50ea9fcd5939855dc52ad6464654fa5bb21f0",
    "4be88fdd1ae5c00b22d1955a03a8b126ccb94979884a0c2bd09f72c00dbb4633",
)
EPOCH = "2038-01-01T00:00:00"
N,FS = 16384,2.
LASER_ASD_HZ = 30.
CARRIER_HZ = C_M_S/LISA_NOMINAL_LASER_WAVELENGTH_M
BAND_HZ = (.001,.04)


class FourierEnsemble:
    """Continuous synthesis of bounded interior positive rFFT coefficients."""
    def __init__(self, frequency_hz, coefficients):
        self.f = np.asarray(frequency_hz)
        self.coeff = np.asarray(coefficients)
        self.omega = 2*np.pi*self.f

    def evaluate(self,j,t,*,difference_s=None):
        """Real Fourier synthesis; optional stable difference x(t-d)-x(t)."""
        q = np.asarray(t,dtype=float)
        out = np.empty(len(q))
        for lo in range(0,len(q),256):
            sl = slice(lo,min(lo+256,len(q)))
            phase = np.exp(1j*q[sl,None]*self.omega)
            if difference_s is not None:
                phase *= np.expm1(-1j*difference_s[sl,None]*self.omega)
            out[sl] = (2/N)*(phase@self.coeff[:,j]).real
        return out


class LaserEnsemble(FourierEnsemble):
    """Three independent finite Gaussian fractional-frequency laser records.

    Interior-bin normalization E[|F_k|^2]=fs*N*S_y/2, with
    S_y=(ASD_nu/nu0)^2. Only the explicit band is populated.
    """
    def __init__(self):
        f = np.fft.rfftfreq(N,1/FS)
        f = f[(f>=BAND_HZ[0])&(f<=BAND_HZ[1])]
        rng = np.random.default_rng(20261229)
        coeff = (np.sqrt(FS*N)/2*LASER_ASD_HZ/CARRIER_HZ
                 *(rng.standard_normal((len(f),3))
                   +1j*rng.standard_normal((len(f),3))))
        super().__init__(f,coeff)


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x)**2)))


def run(orbit_directory: Path, *, return_arrays=False, native=False):
    started = time.perf_counter()
    model = GeometricDelays(tuple(read_esa_oem(
        orbit_directory/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j+1}.oem",
        epoch_tcb=EPOCH,expected_sha256=digest) for j,digest in enumerate(HASHES)))
    t = np.arange(N)/FS
    # Guard the complete nested retardation domain, and use cubic Hermite
    # delays at a 20 s cadence (including analytic rate).
    table = model.tabulate(np.arange(-100.,t[-1]+40.,20.))
    delay_error,rate_error = [],[]
    probes = np.arange(10.,t[-1],31.7)
    for link in LINKS:
        d0,r0 = model.at(link,probes)
        d1,r1 = table.at(link,probes)
        delay_error.append(float(np.max(abs(d0-d1))))
        rate_error.append(float(np.max(abs(r0-r1))))
    laser = LaserEnsemble()
    history = np.column_stack([laser.evaluate(j,t) for j in range(3)])
    links = np.empty((N,6))
    for j,link in enumerate(LINKS):
        s,r = (int(k)-1 for k in link)
        d,rate = model.at(link,t)
        links[:,j] = (1-rate)*laser.evaluate(s,t-d)-history[:,r]
    settings = dict(start_s=0.,cadence_s=1/FS,delays=table)
    x1 = michelson_xyz(links,**settings,generation=1,observable=Measurement.FRACTIONAL_FREQUENCY)
    x2 = michelson_xyz(links,**settings,generation=2,observable=Measurement.FRACTIONAL_FREQUENCY)
    naive = michelson_xyz(links,**settings,generation=2,observable=Measurement.PHASE)
    mask = (x1.valid&x2.valid&naive.valid).all(axis=1)
    oracle = np.empty((mask.sum(),3))
    mismatch = []
    for j in range(3):
        path_p,path_m = michelson_paths(j+1,2)
        dp,jp = retarded_chain(model,t[mask],path_links(path_p))
        dm,jm = retarded_chain(model,t[mask],path_links(path_m))
        # Telescope the exact light paths at the common receiver. Compute
        # tiny differences using expm1, not two nearly equal noisy phases.
        oracle[:,j] = ((jp-jm)*laser.evaluate(j,t[mask]-dm)
                       +jp*laser.evaluate(j,t[mask]-dm,difference_s=dp-dm))
        mismatch.append(float(np.max(abs(dp-dm))))
    row = {
        "source": "ESA CReMA 2.0, MIDA -20 deg, TCB/SUN/EME2000",
        "source_sha256": list(HASHES),
        "epoch_tcb": EPOCH,
        "delay_model": "retarded Euclidean heliocentric light cone, not relativistic SSB",
        "observable": "fractional_frequency",
        "laser_frequency_asd_hz_per_sqrt_hz": LASER_ASD_HZ,
        "carrier_hz": CARRIER_HZ,
        "laser_band_hz": list(BAND_HZ),
        "sample_rate_hz": FS,
        "samples": N,
        "joint_valid_samples": int(mask.sum()),
        "link_sample_bytes": int(links.nbytes),
        "link_order_sender_receiver": list(LINKS),
        "initial_light_times_s": [float(model.at(link,np.array([0.]))[0][0]) for link in LINKS],
        "light_time_rate_ranges_s_per_s": [[float(np.min(table.light_time_rates[:,i])),
                                           float(np.max(table.light_time_rates[:,i]))] for i in range(6)],
        "table_vs_direct_max_delay_error_s": delay_error,
        "table_vs_direct_max_rate_error": rate_error,
        "max_path_mismatch_X2_Y2_Z2_s": mismatch,
        "raw_link_rms": [rms(links[mask,i]) for i in range(6)],
        "tdi1_rms": [rms(x1.xyz[mask,i]) for i in range(3)],
        "tdi2_rms": [rms(x2.xyz[mask,i]) for i in range(3)],
        "unweighted_frequency_tdi2_rms": [rms(naive.xyz[mask,i]) for i in range(3)],
        "exact_path_oracle_rms": [rms(oracle[:,i]) for i in range(3)],
        "tdi2_minus_oracle_rms": [rms(x2.xyz[mask,i]-oracle[:,i]) for i in range(3)],
        "runtime_s": time.perf_counter()-started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    if native:
        from lisa_tdi.native_retarded import michelson_xyz_native
        durations = {}
        native_errors = {}
        for generation, observable, reference in (
            (1, Measurement.FRACTIONAL_FREQUENCY, x1),
            (2, Measurement.FRACTIONAL_FREQUENCY, x2),
            (2, Measurement.PHASE, naive),
        ):
            key = f"tdi{generation}_{observable.value}"
            cfg = dict(settings, generation=generation, observable=observable)
            start = time.perf_counter()
            a = michelson_xyz_native(links, **cfg, workers=1)
            elapsed_one = time.perf_counter()-start
            start = time.perf_counter()
            b = michelson_xyz_native(links, **cfg, workers=4)
            durations[key] = [elapsed_one, time.perf_counter()-start]
            np.testing.assert_array_equal(a.valid, reference.valid)
            np.testing.assert_array_equal(a.valid, b.valid)
            np.testing.assert_array_equal(a.xyz.view(np.uint64), b.xyz.view(np.uint64))
            error = float(np.max(np.abs(a.xyz[a.valid]-reference.xyz[a.valid])))
            native_errors[key] = error
            assert error < 1e-24
            if generation == 2 and observable == Measurement.FRACTIONAL_FREQUENCY:
                assert max(rms(a.xyz[mask,i]-oracle[:,i]) for i in range(3)) < 1e-24
        row.update(native_workers=[1,4], native_call_seconds=durations,
                   native_max_absolute_difference=native_errors,
                   runtime_s=time.perf_counter()-started,
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # Numerical consistency and discriminating controls, not physical
    # mission-level acceptance. A residual may be below numerical precision.
    assert mask.sum()>N-512
    assert max(delay_error)<1e-10
    assert max(rate_error)<1e-11
    assert all(a<.01*b for a,b in zip(row["tdi2_rms"],row["tdi1_rms"]))
    assert all(a<.01*b for a,b in zip(row["tdi2_rms"],row["unweighted_frequency_tdi2_rms"]))
    assert max(row["tdi2_minus_oracle_rms"])<1e-24
    return (row,t[mask],links[mask],x1.xyz[mask],x2.xyz[mask],naive.xyz[mask],oracle) if return_arrays else row


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    parser.add_argument("--native",action="store_true")
    args=parser.parse_args()
    print(json.dumps(run(args.orbit_directory,native=args.native),indent=2))
