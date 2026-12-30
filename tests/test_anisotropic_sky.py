# SPDX-License-Identifier: GPL-3.0-only
import importlib.util
import os
import unittest

import numpy as np

from gw_core.contracts import SampleAxis
from lisa_tdi.anisotropic_sky import AnisotropicSkyDraws, GALACTIC_TO_EQUATORIAL, power_weighted_sky
from lisa_tdi.sky_response import gauss_legendre_sky, isotropic_xyz_response
from lisa_tdi.stochastic_sky import IsotropicSkyDraws, MovingSkyProjector
from test_stochastic_sky import draws, geometry

HAS_NATIVE = importlib.util.find_spec("lisa_tdi_native") is not None


def direction(ra, dec):
    ra, dec = np.radians([ra, dec])
    return np.array([np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)])


class AnisotropicSkyTests(unittest.TestCase):
    def test_galactic_axes(self):
        r = GALACTIC_TO_EQUATORIAL
        np.testing.assert_allclose(r@r.T, np.eye(3), atol=1e-15)
        self.assertAlmostEqual(np.linalg.det(r), 1.)
        # Published J2000 positions of the Galactic centre and l=90 deg, b=0.
        np.testing.assert_allclose(r[:, 0], direction(266.40499, -28.93617), atol=2e-6)
        np.testing.assert_allclose(r[:, 1], direction(318.00438, 48.32964), atol=2e-6)

    def test_power_weights_and_propagation(self):
        n = np.array([[1., 0, 0], [0, 1., 0], [0, 0, 1.]])
        sky = power_weighted_sky(n, [3., 0., 1.])
        np.testing.assert_array_equal(sky.k, -n[[0, 2]])
        np.testing.assert_allclose(sky.weights, [3*np.pi, np.pi])
        for bad in ([1., -1., 1.], [0., 0., 0.], [1., np.nan, 1.], [1., 1.]):
            with self.assertRaises(ValueError):
                power_weighted_sky(n, bad)
        with self.assertRaises(ValueError):
            power_weighted_sky(2*n, [1., 1., 1.])

    @unittest.skipIf(not HAS_NATIVE, "native LISA extension not installed")
    def test_uniform_power_recovers_isotropic_response(self):
        sky = gauss_legendre_sky(4, 8)
        model, _ = geometry()
        options = dict(geometry=model, generation=2)
        a = isotropic_xyz_response([0.], [.01, .05], sky=sky, **options)
        # Rotated polarization bases leave an unpolarized sky unchanged.
        b = isotropic_xyz_response([0.], [.01, .05], sky=power_weighted_sky(-sky.k, sky.weights), **options)
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-12*np.max(abs(a)))

    def test_separate_stream(self):
        sky = gauss_legendre_sky(3, 6)
        iso = draws(SampleAxis(1., 128), sky)
        other = AnisotropicSkyDraws(iso.sample_axis, iso.strain_start_s, iso.total_strain_psd, sky, iso.root_seed)
        np.testing.assert_array_equal(other.draw_node(2, 1), other.draw_node(2, 1))
        k = np.flatnonzero(iso.total_strain_psd)[0]
        self.assertNotEqual(other.draw_node(2, 1)[k, 0], iso.draw_node(2, 1)[k, 0])
        self.assertNotEqual(other.manifest(2)["schema"], iso.manifest(2)["schema"])
        self.assertIsInstance(other, IsotropicSkyDraws)

    @unittest.skipIf(not HAS_NATIVE, "native LISA extension not installed")
    def test_moving_projection_of_one_direction(self):
        _, native = geometry(curved=True)
        axis = SampleAxis(1., 512)
        base = draws(axis, gauss_legendre_sky(3, 6), start=-256.)
        n = direction(40., 10.)[None]
        one = AnisotropicSkyDraws(axis, -256., base.total_strain_psd, power_weighted_sky(n, [2.]), 5)
        # Splitting a source in two halves conserves its expected power.
        two = AnisotropicSkyDraws(axis, -256., base.total_strain_psd,
                                  power_weighted_sky(np.repeat(n, 2, axis=0), [1., 1.]), 6)
        power = []
        for d in (one, two):
            p = MovingSkyProjector(d, geometry=native, observation_axis=SampleAxis(.5, 64),
                observation_start_s=0., generation=2, max_geometry_bytes=10**7)
            power.append(np.mean([p.draw_xyz(r)**2 for r in range(200)]))
        self.assertAlmostEqual(power[0]/power[1], 1., delta=.15)


class NativeAvailability(unittest.TestCase):
    def test_required_native(self):
        if os.environ.get("LISA_TDI_REQUIRE_NATIVE") == "1":
            self.assertTrue(HAS_NATIVE)


if __name__ == "__main__":
    unittest.main()
