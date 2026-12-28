import unittest

import numpy as np

from lisa_tdi.ephemeris import C_M_S, GeometricDelays, HermiteOrbit
from lisa_tdi.michelson import Measurement, michelson_xyz, static_michelson_transfer
from lisa_tdi.optical_links import LINKS
from lisa_tdi.plane_wave import PolarizationFrame, link_response, xyz_response


def orbit(positions, velocities=None):
    if velocities is None:
        velocities = np.zeros_like(positions)
    t = np.array([-1000., -500., 500., 1000.])
    return GeometricDelays(tuple(HermiteOrbit(
        t, p+t[:, None]*v, np.broadcast_to(v, (len(t), 3)))
        for p, v in zip(positions, velocities)))


class PlaneWaveTests(unittest.TestCase):
    def setUp(self):
        self.positions = C_M_S*np.array([[3., 2., 4.], [11., 2., 4.], [5., 10., 4.]])
        self.static = orbit(self.positions)
        self.frame = PolarizationFrame(np.array([1., 0, 0]), np.array([0, 1., 0]),
                                       np.array([0, 0, 1.]))
        self.times = np.array([0., 11.5, 37.])
        self.f = 0.023

    def test_static_link_endpoint_difference(self):
        expected = np.empty((len(self.times), 6, 2), complex)
        for j, label in enumerate(LINKS):
            s, r = (int(i)-1 for i in label)
            d = (self.positions[r]-self.positions[s])/C_M_S
            tau = np.linalg.norm(d)
            n = d/tau
            phase_s = self.times-tau-self.positions[s, 2]/C_M_S
            phase_r = self.times-self.positions[r, 2]/C_M_S
            difference = np.exp(2j*np.pi*self.f*phase_s)-np.exp(2j*np.pi*self.f*phase_r)
            expected[:, j] = difference[:, None]*np.array(
                [n[0]**2-n[1]**2, 2*n[0]*n[1]])/(2*(1-n[2]))
        np.testing.assert_allclose(link_response(self.times, self.f, geometry=self.static,
                                                frame=self.frame), expected, atol=2e-15, rtol=2e-14)

    def test_stationary_transfer_equivalence(self):
        tau = np.array([self.static.at(link, self.times)[0][0] for link in LINKS])
        links = link_response(self.times, self.f, geometry=self.static, frame=self.frame)
        for generation in (1, 2):
            w = static_michelson_transfer(np.array([self.f]), tau, generation=generation)[0]
            direct = xyz_response(self.times, self.f, geometry=self.static, frame=self.frame,
                                  generation=generation)
            np.testing.assert_allclose(direct, np.einsum("ab,tbp->tap", w, links),
                                       atol=2e-14, rtol=2e-14)

    def test_parallel_limit_and_zero_frequency(self):
        frame = PolarizationFrame([0, 1, 0], [0, 0, 1], [1, 0, 0])
        value = link_response(self.times, self.f, geometry=self.static, frame=frame)
        np.testing.assert_array_equal(value[:, LINKS.index("12")], 0)
        np.testing.assert_array_equal(value[:, LINKS.index("21")], 0)
        np.testing.assert_array_equal(link_response(self.times, 0, geometry=self.static,
                                                    frame=self.frame), 0)
        # Near-collinear power must decrease quadratically in angle.
        vals = []
        for angle in (1e-4, 1e-5, 1e-6):
            k = np.array([np.cos(angle), 0, np.sin(angle)])
            frame = PolarizationFrame([0, 1, 0], np.cross(k, [0, 1, 0]), k)
            vals.append(abs(link_response(self.times, self.f, geometry=self.static,
                                          frame=frame)[0, LINKS.index("12"), 0]))
        np.testing.assert_allclose(np.array(vals[:-1])/vals[1:], 100, rtol=1e-6)

    def test_translation_phase(self):
        shift = C_M_S*np.array([0, 0, 12.])
        other = orbit(self.positions+shift)
        for geometry in (self.static, other):
            self.assertTrue(np.isfinite(link_response(self.times, self.f, geometry=geometry,
                                                      frame=self.frame)).all())
        a = xyz_response(self.times, self.f, geometry=self.static, frame=self.frame, generation=2)
        b = xyz_response(self.times, self.f, geometry=other, frame=self.frame, generation=2)
        np.testing.assert_allclose(b, a*np.exp(-2j*np.pi*self.f*12), rtol=5e-14, atol=5e-14)

    def test_moving_direct_and_sampled_observations(self):
        velocities = C_M_S*np.array([[1e-4, 0., 0.], [1.01e-4, 2e-6, -1e-6],
                                     [0.98e-4, 1e-6, 3e-6]])
        moving = orbit(self.positions, velocities)
        t = 0.5*np.arange(512)
        h = np.array([1.2e-21, 0.8e-21j])
        y = (link_response(t, self.f, geometry=moving, frame=self.frame) @ h).real
        for g in (1, 2):
            sampled = michelson_xyz(y, start_s=0, cadence_s=0.5, delays=moving,
                                   generation=g, observable=Measurement.FRACTIONAL_FREQUENCY)
            valid = sampled.valid.all(axis=1)
            direct = (xyz_response(t[valid], self.f, geometry=moving,
                                   frame=self.frame, generation=g) @ h).real
            self.assertGreater(valid.sum(), 300)
            np.testing.assert_allclose(sampled.xyz[valid], direct, atol=3e-34, rtol=6e-13)
            # Superposition of deterministic link-level signals and an arbitrary
            # independent noise fixture must hold on identical valid support.
            rng = np.random.default_rng(42)
            noise = rng.normal(size=y.shape)*1e-21
            kw = dict(start_s=0, cadence_s=0.5, delays=moving, generation=g,
                      observable=Measurement.FRACTIONAL_FREQUENCY)
            n = michelson_xyz(noise, **kw)
            combined = michelson_xyz(noise+y, **kw)
            np.testing.assert_array_equal(combined.valid, sampled.valid)
            np.testing.assert_allclose(combined.xyz[valid], sampled.xyz[valid]+n.xyz[valid],
                                       rtol=1e-12, atol=2e-35)

    def test_reject_invalid(self):
        with self.assertRaises(ValueError):
            PolarizationFrame([1, 0, 0], [0, 1, 0], [0, 0, -1])
        for f in (-1, np.nan, 1j):
            with self.assertRaises(ValueError):
                link_response(self.times, f, geometry=self.static, frame=self.frame)
        with self.assertRaises(ValueError):
            xyz_response(np.array([-995.]), self.f, geometry=self.static,
                         frame=self.frame, generation=2)


if __name__ == "__main__":
    unittest.main()
