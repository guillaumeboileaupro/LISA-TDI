# SPDX-License-Identifier: GPL-3.0-only
"""TDI on LISA Instrument data with clocks, sidebands and measured ranges.

Three clocks with offsets, drifts and noise sample the beatnotes, lasers are
locked, and pseudoranges carry noise and biases. Every input of the processing
is a simulated measurement: carriers, sidebands, beatnote frequencies and
pseudoranges. A, E and T are compared with the LISA-Noise sideband model.
Angular jitter and tilt-to-length coupling are off: LISA-Noise does not model them.
Levels are the simulator defaults, not a mission calibration.
"""
import argparse
import json
from importlib.metadata import version
from pathlib import Path
import resource
import tempfile
import time

import numpy as np
from gw_constants import C_M_S
from gw_core.contracts import SampleAxis
from gw_core.spectral_provenance import EmpiricalSampling
from lisa_noise.sideband_topology import SIDEBAND_PRIMITIVES, sideband_terms
from lisainstrument import Instrument
from lisainstrument.noisy.noise_defs_lisa import NoiseDefModulation
from lisainstrument.streams.numpy_store import store_bundle_numpy

from lisa_tdi.clock_correction import differential_clocks, eta_clock_gains, michelson_clock_noise
from lisa_tdi.intermediary import MOSAS, _CYCLIC, _adjacent
from lisa_tdi.michelson import michelson_paths, path_links, static_michelson_transfer
from lisa_tdi.native_broadband import NativeGeometry
from lisa_tdi.optical_links import LINKS
from lisa_tdi.retarded import TabulatedDelays
from lisa_tdi.segment_spectra import expected_estimate
from moving_arm_laser_pilot import EPOCH, HASHES
from simulated_measurement_pilot import (BAND, DAY, DT, EDGE, ROTATION, SEGMENT, SOURCE_BAND, agreement,
                                         autos, own_tdi, primitive_psd, segments, write_orbits)

# Reciprocal backlink noise and longitudinal bench jitter must cancel in TDI.
CANCELLED = ["reciprocal_backlink", "longitudinal-jitters"]
NOISES = ["laser", "clock", "modulation", "test-mass", "backlink", "oms", "ranging"]+CANCELLED
KINDS = ("sci", "ref", "tmi", "sci_sb", "ref_sb")
STREAMS = dict(zip(KINDS, ("sci_carrier", "ref_carrier", "tmi_carrier", "sci_usb", "ref_usb")))
# One metre of ranging error on each link, signs chosen not to cancel.
BIAS = dict(zip(MOSAS, np.array([1., -1., 1., 1., -1., 1.])/C_M_S))
READOUT_KNEE = .002


def simulate(path, size, seed, *, without=(), **change):
    sim = Instrument(size=size, dt=DT, t0=0., seed=seed, orbits=str(path), orbit_dataset="tcb/ltt",
                     lock="N1-12", ranging_biases=BIAS, **change)
    sim.disable_all_noises(excluding=[n for n in NOISES if n not in without])
    streams = sim.get_model().get_streams()
    names = {"mprs"} | {f"{s}_{q}" for s in STREAMS.values() for q in ("fluctuations", "offsets")}
    data = store_bundle_numpy(streams, {i for i in streams.output_ids if i[-2] in names}).as_dict()
    found = {(i[-2], i[-1]): np.broadcast_to(np.asarray(x), (size,)) for i, x in data.items()}

    def table(name, scale):
        return np.stack([found[name, m] for m in MOSAS], axis=1)/scale
    nu = sim.central_freq
    return dict(noise={k: table(f"{s}_fluctuations", nu) for k, s in STREAMS.items()},
                gain={k: table(f"{s}_offsets", nu) for k, s in STREAMS.items()},
                ranges=table("mprs", 1.), lag=sim.aafilter_group_delay,
                modulation=np.array([sim.modulation_freqs[m] for m in MOSAS])/nu,
                levels=dict(modulation=dict(sim.modulation_asds), oms_sci_sb=dict(sim.oms_sci_usb_asds),
                            oms_ref_sb=dict(sim.oms_ref_usb_asds)), ranging_asd=sim.ranging_asds["12"],
                clock_rates=dict(sim.clock_freqoffsets))


def measured_delays(ranges, start, degree=6):
    """Pseudoranges smoothed by one polynomial per link, and their scatter."""
    n = len(ranges)
    t = start+DT*np.arange(n)
    grid = np.linspace(t[0]-200., t[-1]+200., max(3, int(n*DT/100)))
    tau, rate, left = (np.empty((len(grid), 6)), np.empty((len(grid), 6)), np.empty(6))
    for k, link in enumerate(LINKS):
        x = ranges[:, MOSAS.index(link[::-1])]
        fit = np.polynomial.Polynomial.fit(t, x-x[0], degree)
        tau[:, k], rate[:, k] = x[0]+fit(grid), fit.deriv()(grid)
        left[k] = np.std(x-x[0]-fit(t))
    return TabulatedDelays(grid, tau, rate), left


def process(data, delays, *, correct=True):
    start, noise, gain = -data["lag"], data["noise"], data["gain"]
    xyz = own_tdi(noise, start, delays, 2)@ROTATION  # own_tdi returns A, E, T
    if not correct:
        return xyz@ROTATION.T
    grid = dict(start_s=start, cadence_s=DT, delays=delays)
    clocks, _ = differential_clocks(noise["sci"], noise["ref"], noise["sci_sb"], noise["ref_sb"],
                                    data["modulation"], **grid)
    near, far = eta_clock_gains(gain["sci"], gain["ref"], gain["tmi"])
    return (xyz-michelson_clock_noise(clocks, near, far, generation=2, **grid))@ROTATION.T


def model_psd(f, levels):
    """Extends primitive_psd to the 57 primitives. Clocks and lasers are zero.

    Sideband levels are read from the simulator. Its modulation noise follows a
    digital approximation of A^2 f^(2/3), about 10 % above it in this band; the
    spectrum of that approximation is used, since it is what the data contain.
    """
    extra = np.zeros((len(f), 18))
    for k, name in enumerate(SIDEBAND_PRIMITIVES[39:]):
        family, mosa = name.rsplit("_", 1)
        if family == "modulation":
            noise = NoiseDefModulation(levels[family][mosa], 5e-5, 4/DT, name)
            extra[:, k] = 2*noise.discrete_psd_twosided(f)
        else:
            extra[:, k] = (levels[family][mosa]*2*np.pi*f/C_M_S)**2*(1+(READOUT_KNEE/f)**4)
    return np.concatenate([primitive_psd(f), extra], axis=1)


def model_csd(f, tau, gains, modulation, levels, only=None):
    """A/E/T density of the corrected measurements, arms and beatnotes frozen."""
    rows, far_rows = np.zeros((30, 57)), np.zeros((30, 57))
    for row, primitive, reception, value in sideband_terms(gains.ravel(), np.ones(6), modulation):
        if reception is None:
            rows[row, primitive] += value
        elif primitive >= 39:
            # Modulation noise of the distant beam; its laser and clock cancel.
            far_rows[row, primitive] += value
    k = {m: i for i, m in enumerate(MOSAS)}
    sci, ref, tmi, sci_sb, ref_sb = rows.reshape(5, 6, 57)
    eta, clock = np.empty((len(f), 6, 57), complex), np.empty((len(f), 6, 57), complex)
    for n, link in enumerate(LINKS):
        here = link[::-1]
        i, j = k[here], k[link]
        delay = np.exp(-2j*np.pi*f*tau[n])[:, None]
        local, remote = sci[i]+(ref[i]-tmi[i])/2, (ref[j]-tmi[j])/2
        if here in _CYCLIC:
            remote = remote+(ref[j]-ref[k[_adjacent(link)]])/2
        else:
            local = local+(ref[k[_adjacent(here)]]-ref[i])/2
        eta[:, n] = local+delay*remote
        r, far = sci_sb[i]-sci[i], far_rows[18+i]
        if here not in _CYCLIC:
            a = k[_adjacent(here)]
            r = r+ref_sb[a]-ref[a]
        if link not in _CYCLIC:
            a = k[_adjacent(link)]
            far = far-(ref_sb[a]-ref[a])
        clock[:, n] = (r+delay*far)/modulation[j]
    xyz = static_michelson_transfer(f, tau, generation=2)@eta
    near, away = eta_clock_gains(*gains[:3])
    for row in range(3):
        for sign, path in zip((1, -1), michelson_paths(row+1, 2)):
            chain = [LINKS.index(x) for x in path_links(path)]
            ahead, lags = 0., np.concatenate([[0.], np.cumsum(tau[chain])])
            for m in reversed(range(len(chain))):
                ahead += away[chain[m]]
                xyz[:, row] -= sign*ahead*np.exp(-2j*np.pi*f*lags[m])[:, None]*clock[:, chain[m]]
                ahead += near[chain[m]]
    h = ROTATION@xyz
    psd = model_psd(f, levels)
    if only is not None:
        psd = psd*[p.startswith(only) for p in SIDEBAND_PRIMITIVES]
    return (h*psd[:, None])@h.conj().swapaxes(1, 2)


def run(directory, count, seed):
    started = time.perf_counter()
    size = count*SEGMENT+2*EDGE
    paths = [directory/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j+1}.oem" for j in range(3)]
    raw = NativeGeometry.from_esa_oem(paths, epoch_tcb=EPOCH, expected_sha256=HASHES)
    grid = np.arange(-3000., size*DT+3001., 100.)
    true = raw.tabulate(DAY*86400.+grid)
    true = type(true)(grid, true.light_times_s, true.light_time_rates)
    with tempfile.TemporaryDirectory() as tmp:
        orbit = Path(tmp)/"orbits.h5"
        write_orbits(orbit, true)
        full = simulate(orbit, size, seed)
        calm_clock = simulate(orbit, size, seed, clock_asds=0.)
        calm_laser = simulate(orbit, size, seed, laser_asds=0.)
        pure = simulate(orbit, size, seed, modulation_asds=0.)
        still = simulate(orbit, size, seed, without=CANCELLED)
    simulated = time.perf_counter()-started
    delays, scatter = measured_delays(full["ranges"], -full["lag"])
    inside = slice(EDGE, EDGE+count*SEGMENT)
    f = np.fft.rfftfreq(SEGMENT, DT)
    use = (f >= BAND[0]) & (f <= BAND[1])
    source = SampleAxis(1/DT, 4*SEGMENT)
    nodes = np.fft.rfftfreq(source.sample_count, DT)
    nodes = nodes[(nodes >= SOURCE_BAND[0]) & (nodes <= SOURCE_BAND[1])]
    sampling = EmpiricalSampling(SampleAxis(1/DT, count*SEGMENT), SEGMENT, 0, count, 0, "hann", False)
    centres = EDGE+(np.arange(count)*SEGMENT+SEGMENT//2)
    middle = centres*DT-full["lag"]
    tau = np.stack([delays.at(link, middle)[0] for link in LINKS], axis=1)
    gains = np.stack([[full["gain"][k][c] for k in KINDS] for c in centres])

    def expected(only=None):
        csd = np.stack([model_csd(nodes, x, g, full["modulation"], full["levels"], only)
                        for x, g in zip(tau, gains)])
        return expected_estimate(nodes, csd, source_axis=source, sampling=sampling)[use]
    clean = process(full, delays)[inside]
    power = autos(segments(clean)[:, use]).mean(axis=0)

    def ratio(x):
        r = np.sqrt(autos(segments(x)[:, use]).mean(axis=0)/power)
        return dict(median=np.median(r, axis=0).tolist(), maximum=r.max(axis=0).tolist())
    theory = expected()
    return dict(
        versions={p: version(p) for p in ("lisainstrument", "numpy")}, day=DAY, seed=seed, samples=size,
        segments=count, segment_s=SEGMENT*DT, band_hz=list(BAND), bins=int(use.sum()),
        clock_rates=full["clock_rates"], ranging_bias_m=1.,
        ranging_scatter_over_noise=(scatter/(full["ranging_asd"]*np.sqrt(.5/DT))).tolist(),
        clock_left_over_noise=ratio(clean-process(calm_clock, delays)[inside]),
        clock_uncorrected_over_noise=ratio(process(full, delays, correct=False)[inside]
                                           - process(calm_clock, delays, correct=False)[inside]),
        laser_left_over_noise=ratio(clean-process(calm_laser, delays)[inside]),
        all_noise=agreement(clean, f, use, theory),
        modulation_noise_alone=agreement(clean-process(pure, delays)[inside], f, use, expected("modulation")),
        cancelled_noises_left_over_noise=ratio(clean-process(still, delays)[inside]),
        simulation_s=simulated, runtime_s=time.perf_counter()-started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def check(out):
    assert max(out["clock_left_over_noise"]["median"]) < 5e-3
    assert min(out["clock_uncorrected_over_noise"]["median"]) > .3
    assert max(out["laser_left_over_noise"]["median"]) < .05
    assert max(out["cancelled_noises_left_over_noise"]["median"]) < .01
    assert out["all_noise"]["max_sigma"] < 4.5
    assert out["modulation_noise_alone"]["max_sigma"] < 4.5
    assert .9 < min(out["ranging_scatter_over_noise"]) and max(out["ranging_scatter_over_noise"]) < 1.1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory", type=Path)
    parser.add_argument("--segments", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20270104)
    a = parser.parse_args()
    out = run(a.orbit_directory, a.segments, a.seed)
    print(json.dumps(out, indent=2))
    check(out)


if __name__ == "__main__":
    main()
