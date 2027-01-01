# SPDX-License-Identifier: GPL-3.0-only
import importlib.util
import os
import unittest

import numpy as np

from lisa_tdi.ephemeris import GeometricDelays, HermiteOrbit
from lisa_tdi.native_broadband import NativeGeometry
from lisa_tdi.native_relativistic import NativeRelativisticDelays
from lisa_tdi.optical_links import LINKS
from lisa_tdi.relativistic import Body, ProperClock, RelativisticDelays

GM, RADIUS, DAY = 1.327e20, 1.5e11, 86400.
OMEGA = np.sqrt(GM/RADIUS**3)
T = np.arange(-10., 41.)*DAY
DRIFT = np.array([900., -500., 700.])


def circle(radius, omega, phase, tilt=0.):
    a = omega*T+phase
    x = radius*np.column_stack((np.cos(a), np.sin(a)*np.cos(tilt), np.sin(a)*np.sin(tilt)))
    v = radius*omega*np.column_stack((-np.sin(a), np.cos(a)*np.cos(tilt), np.cos(a)*np.sin(tilt)))
    return T, x+T[:, None]*DRIFT, v+DRIFT


# Different angular speeds, so that arm lengths change quickly.
CRAFT = [circle(RADIUS, OMEGA*w, p, i) for p, i, w in ((0., 0., 1.), (.016, .001, 1.01), (.007, .016, .99))]
# A Sun moving with the whole system, and a heavy planet.
BODIES = [(GM, (T, T[:, None]*DRIFT, np.tile(DRIFT, (len(T), 1)))), (GM/1000, circle(7.8e11, 1.7e-8, 1.))]


class NativeRelativisticTests(unittest.TestCase):
    def setUp(self):
        if importlib.util.find_spec("lisa_tdi_native") is None:
            if os.environ.get("LISA_TDI_REQUIRE_NATIVE") == "1":
                self.fail("native extension required")
            self.skipTest("native extension not installed")
        orbits = [HermiteOrbit(*s) for s in CRAFT]
        bodies = tuple(Body(gm, HermiteOrbit(*s)) for gm, s in BODIES)
        self.reference = RelativisticDelays(GeometricDelays(tuple(orbits)), bodies)
        self.clocks = [ProperClock(o, bodies, zero_s=DAY, start_s=T[1], stop_s=T[-2]) for o in orbits]
        self.native = NativeRelativisticDelays(NativeGeometry(CRAFT), BODIES)

    def test_light_times_and_rates(self):
        t = np.linspace(-5., 30., 23)*DAY+123.
        a, b = self.native.light_times(t), self.native.light_times(t, workers=4)
        step = 2000.
        for k, link in enumerate(LINKS):
            # Positions of 1.5e11 m are rounded to 3e-5 m, 1e-13 s.
            np.testing.assert_allclose(a.light_time_s[:, k], self.reference.light_time(link, t), rtol=0, atol=3e-13)
            np.testing.assert_allclose(a.shapiro_s[:, k], self.reference.shapiro(link, t), rtol=1e-11)
            # Reference without rate: differences of the delay on both sides.
            flat = self.reference.geometry
            delay = [self.reference.light_time(link, t+s)-flat.at(link, t+s)[0] for s in (-step, step)]
            expected = flat.at(link, t)[1]+(delay[1]-delay[0])/(2*step)
            np.testing.assert_allclose(a.rate[:, k], expected, rtol=0, atol=2e-17)
            self.assertGreater(np.max(abs(a.rate[:, k]-flat.at(link, t)[1])), 1e-15)
        for name in ("shapiro_s", "light_time_s", "rate"):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
        table = self.native.tabulate(t)
        np.testing.assert_array_equal(table.light_times_s, a.light_time_s)

    def test_clocks_and_pseudoranges(self):
        t = np.linspace(-5., 30., 23)*DAY+123.
        clocks = self.native.clocks(zero_s=DAY, start_s=T[1], stop_s=T[-2])
        ranges, deviation = self.native.pseudoranges(t, clocks, workers=3)
        for s in range(3):
            np.testing.assert_allclose(deviation[:, s], self.clocks[s].deviation(t), rtol=0, atol=1e-15)
        for k, link in enumerate(LINKS):
            np.testing.assert_allclose(ranges[:, k], self.reference.pseudorange(link, t, self.clocks),
                                       rtol=0, atol=3e-13)

    def test_invalid_inputs(self):
        clocks = self.native.clocks(zero_s=DAY, start_s=T[1], stop_s=T[-2])
        geometry = NativeGeometry(CRAFT)
        for call in (lambda: NativeRelativisticDelays(geometry, []),
                     lambda: NativeRelativisticDelays(None, BODIES),
                     lambda: NativeRelativisticDelays(geometry, [(-1., BODIES[0][1])]),
                     lambda: self.native.light_times([T[0]]),
                     lambda: self.native.light_times([DAY], workers=0),
                     lambda: self.native.pseudoranges([39.5*DAY], clocks),
                     lambda: self.native.clocks(zero_s=1., start_s=2., stop_s=3.)):
            with self.assertRaises(ValueError):
                call()


if __name__ == "__main__":
    unittest.main()
