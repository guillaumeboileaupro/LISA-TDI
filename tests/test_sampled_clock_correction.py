# SPDX-License-Identifier: GPL-3.0-only
"""Sampled clock correction against the nested equations of the spectral kernel."""
import unittest

import numpy as np

from lisa_tdi.clock_correction import (differential_clocks, eta_clock_gains,
                                       michelson_clock_noise)
from lisa_tdi.intermediary import eta_links
from lisa_tdi.michelson import Measurement, michelson_xyz
from lisa_tdi.optical_links import LINKS
from test_clock_correction import MOSAS, P, ROWS, adjacent, calibration, nested
from test_compiled_response import RATE, TAU, table

DT = 1.
START = -60.


def measurements(f, amplitude, cal, t):
    """30 beatnotes of one tone in each primitive, on affine arms."""
    gain = dict(zip(ROWS, cal.clock_gains))
    optical, m = dict(zip(MOSAS, cal.optical_ratios)), dict(zip(MOSAS, cal.modulation_ratios))

    def x(name, u):
        return (amplitude[P.index(name)]*np.exp(2j*np.pi*f*u)).real

    def beam(a, u, sideband):
        y = x(f"laser_{a}", u)
        return y+m[a]*(x(f"clock_{a[0]}", u)+x(f"modulation_{a}", u)) if sideband else y
    out = {}
    for name in ROWS:
        kind, a = name.rsplit("_", 1)
        sideband = kind.endswith("sb")
        if kind.startswith("sci"):
            k = LINKS.index(a[::-1])
            y = (1-RATE[k])*beam(a[::-1], t-TAU[k]-RATE[k]*t, sideband)
        else:
            y = beam(adjacent(a), t, sideband)+x(f"backlink_{a}", t)
        y = y-beam(a, t, sideband)+x(f"oms_{kind}_{a}", t)-gain[name]*x(f"clock_{a[0]}", t)
        out[name] = y-2*optical[a]*x(f"tm_{a}", t) if kind == "tmi" else y
    return [np.stack([out[f"{k}_{a}"] for a in MOSAS], axis=1)
            for k in ("sci", "ref", "tmi", "sci_sb", "ref_sb")]


def corrected(f, amplitude, cal, generation, gains=None, correct=True):
    t = START+DT*np.arange(300)
    sci, ref, tmi, sci_sb, ref_sb = measurements(f, amplitude, cal, t)
    grid = dict(start_s=START, cadence_s=DT, delays=table(RATE), degree=31)
    eta, ok = eta_links(sci, ref, tmi, **grid)
    use = np.flatnonzero(ok.all(axis=1))
    part = slice(use[0], use[-1]+1)
    r = michelson_xyz(eta[part], start_s=t[part][0], cadence_s=DT, delays=table(RATE),
                      generation=generation, observable=Measurement.FRACTIONAL_FREQUENCY, degree=31)
    xyz = np.full((len(t), 3), np.nan)
    xyz[part] = np.where(r.valid if r.valid.ndim == 2 else r.valid[:, None], r.xyz, np.nan)
    if correct:
        clocks, _ = differential_clocks(sci, ref, sci_sb, ref_sb, cal.modulation_ratios, **grid)
        g = np.reshape(cal.clock_gains, (5, 6)) if gains is None else gains
        xyz = xyz-michelson_clock_noise(clocks, *eta_clock_gains(*g[:3]), generation=generation, **grid)
    good = np.isfinite(xyz).all(axis=1)
    return t[good], xyz[good]


class SampledClockTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.amplitude = rng.normal(size=57)+1j*rng.normal(size=57)
        self.rng = rng

    def test_every_primitive_against_nested_equations(self):
        from lisa_tdi.spectral_secondary import SidebandCalibration
        cal = SidebandCalibration(self.rng.uniform(-.3, .3, 30), self.rng.uniform(.8, 1.2, 6),
                                  self.rng.uniform(.2, .5, 6))
        for generation in (1, 2):
            for f in (.003, .05):
                t, xyz = corrected(f, self.amplitude, cal, generation)
                self.assertGreater(len(t), 100)
                expected = (nested(f, t, generation, RATE, cal)@self.amplitude).real
                error = np.max(abs(xyz-expected))/np.std(expected)
                self.assertLess(error, 1e-10)
                print(f"sampled clock correction TDI-{generation} {f} Hz: error={error:.1e}")

    def test_clock_cancels_with_consistent_beatnotes(self):
        cal = calibration()
        clocks_only = np.zeros(57, complex)
        clocks_only[36:39] = self.amplitude[36:39]
        for generation in (1, 2):
            _, raw = corrected(.02, clocks_only, cal, generation, correct=False)
            _, clean = corrected(.02, clocks_only, cal, generation)
            self.assertLess(np.std(clean), 1e-10*np.std(raw))
        # Sampled gains, constant in value, give the same result.
        n = 300
        gains = [np.tile(g, (n, 1)) for g in np.reshape(cal.clock_gains, (5, 6))]
        _, same = corrected(.02, self.amplitude, cal, 2, gains=gains)
        _, fixed = corrected(.02, self.amplitude, cal, 2)
        np.testing.assert_allclose(same, fixed, atol=1e-12)
        # The opposite sign of the gains doubles the clock noise instead.
        wrong = [-g for g in np.reshape(cal.clock_gains, (5, 6))]
        _, bad = corrected(.02, clocks_only, cal, 2, gains=wrong)
        self.assertGreater(np.std(bad), 1.5*np.std(raw))

    def test_invalid_input(self):
        x = np.zeros((100, 6))
        grid = dict(start_s=0., cadence_s=1., delays=table(RATE))
        for bad in (x[:, :5], x[:10], x+np.nan, x*1j):
            with self.assertRaises(ValueError):
                differential_clocks(bad, bad, bad, bad, np.ones(6), **grid)
        with self.assertRaises(ValueError):
            differential_clocks(x, x, x, x, np.zeros(6), **grid)
        with self.assertRaises(ValueError):
            eta_clock_gains(np.zeros(5), np.zeros(5), np.zeros(5))
        with self.assertRaises(ValueError):
            michelson_clock_noise(x, np.zeros((99, 6)), np.zeros((99, 6)), generation=2, **grid)
        with self.assertRaises(ValueError):
            michelson_clock_noise(x*np.nan, np.zeros(6), np.zeros(6), generation=2, **grid)


if __name__ == "__main__":
    unittest.main()
