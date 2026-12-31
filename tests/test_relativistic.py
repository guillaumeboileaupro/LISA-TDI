# SPDX-License-Identifier: GPL-3.0-only
import unittest

import numpy as np

from lisa_tdi.ephemeris import C_M_S, GeometricDelays, HermiteOrbit
from lisa_tdi.optical_links import LINKS
from lisa_tdi.relativistic import (L_B, Body, ProperClock, RelativisticDelays, barycentric,
    shapiro_delay, tcb_compatible)

GM = 1.327e20
RADIUS = 1.5e11
OMEGA = np.sqrt(GM/RADIUS**3)
DAY = 86400.
T = np.arange(-10., 41.)*DAY


def circle(phase, tilt=0., drift=(0., 0., 0.)):
    a = OMEGA*T+phase
    drift = np.asarray(drift)
    x = RADIUS*np.column_stack((np.cos(a), np.sin(a)*np.cos(tilt), np.sin(a)*np.sin(tilt)))
    v = RADIUS*OMEGA*np.column_stack((-np.sin(a), np.cos(a)*np.cos(tilt), np.cos(a)*np.sin(tilt)))
    return T, x+T[:, None]*drift, v+drift


def constellation(drift=(0., 0., 0.)):
    states = [circle(p, i, drift) for p, i in ((0., 0.), (.016, .001), (.007, .016))]
    drift = np.asarray(drift)
    sun = HermiteOrbit(T, T[:, None]*drift, np.tile(drift, (len(T), 1)))
    return GeometricDelays(tuple(HermiteOrbit(*s) for s in states)), Body(GM, sun)


def clocks(geometry, bodies, zero=0.):
    return [ProperClock(o, bodies, zero_s=zero, start_s=T[1], stop_s=T[-2]) for o in geometry.spacecraft]


class RelativisticTests(unittest.TestCase):
    def test_shapiro_is_the_integral_of_the_potential(self):
        a, b = np.array([[1.5e11, 0., 1e9]]), np.array([[1.49e11, 2.4e9, 0.]])
        nodes, weights = np.polynomial.legendre.leggauss(30)
        line = a+(b-a)*(nodes[:, None]+1)/2
        bodies, gms = [np.zeros((1, 3)), np.array([[7e11, 1e11, 0.]])], [GM, GM/1000]
        length = np.linalg.norm(b-a)
        expected = sum(2*g/C_M_S**3*length/2*np.sum(weights/np.linalg.norm(line-p, axis=1))
                       for p, g in zip(bodies, gms))
        np.testing.assert_allclose(shapiro_delay(a, b, bodies, gms), expected, rtol=1e-12)

    def test_clock_on_a_circular_orbit(self):
        geometry, sun = constellation()
        t = np.array([-8.3, 0., 1e-3, 17.77, 38.])*DAY
        expected = -1.5*GM/(RADIUS*C_M_S**2)*(t-DAY)
        for clock in clocks(geometry, [sun], zero=DAY):
            np.testing.assert_allclose(clock.deviation(t), expected, rtol=0, atol=1e-13)
        with self.assertRaises(ValueError):
            clock.deviation(np.array([40*DAY]))

    def test_light_time_solves_the_delayed_cone(self):
        geometry, sun = constellation()
        model = RelativisticDelays(geometry, (sun,))
        t = np.linspace(-5., 30., 7)*DAY
        for link in LINKS:
            tau = model.light_time(link, t)
            s, r = (int(i)-1 for i in link)
            flat = np.linalg.norm(geometry.spacecraft[r].state(t)[0]
                                  -geometry.spacecraft[s].state(t-tau)[0], axis=1)/C_M_S
            # Positions of 1.5e11 m are rounded to 3e-5 m, 1e-13 s.
            np.testing.assert_allclose(flat+model.shapiro(link, t), tau, rtol=0, atol=2e-13)

    def test_common_velocity_only_shifts_clock_synchronization(self):
        # Light times depend on the frame, readings of the clocks do not, up to
        # the constant set by zeroing both clocks at one coordinate time.
        t = np.linspace(-5., 35., 41)*DAY
        light, ranges = [], []
        for drift in ((0., 0., 0.), (900., -500., 700.)):
            geometry, sun = constellation(drift)
            model, c = RelativisticDelays(geometry, (sun,)), clocks(geometry, [sun])
            light.append([model.light_time(k, t) for k in LINKS])
            ranges.append([model.pseudorange(k, t, c) for k in LINKS])
        light, ranges = (np.ptp(np.subtract(*x), axis=1) for x in (light, ranges))
        self.assertGreater(light.max(), 5e-6)
        self.assertLess(ranges.max(), 1e-4*light.max())

    def test_state_transformations(self):
        states = circle(0.)
        t, x, v = tcb_compatible(states)
        np.testing.assert_allclose(x*(1-L_B), states[1], rtol=1e-15)
        self.assertIs(v, states[2])
        _, sun = constellation((13., 0., 5.))
        t, x, v = barycentric(states, sun.orbit)
        np.testing.assert_allclose(v-states[2], np.tile([13., 0., 5.], (len(T), 1)), atol=1e-7)
        np.testing.assert_allclose(x-states[1], T[:, None]*np.array([13., 0., 5.]), atol=1e-3)

    def test_invalid_inputs(self):
        geometry, sun = constellation()
        for call in (lambda: Body(-1., sun.orbit), lambda: RelativisticDelays(geometry, ()),
                     lambda: RelativisticDelays(None, (sun,)),
                     lambda: RelativisticDelays(geometry, (sun,)).light_time("11", T[2:4]),
                     lambda: ProperClock(sun.orbit, [sun], zero_s=1., start_s=2., stop_s=3.)):
            with self.assertRaises(ValueError):
                call()


if __name__ == "__main__":
    unittest.main()
