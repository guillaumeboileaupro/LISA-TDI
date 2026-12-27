# SPDX-License-Identifier: GPL-3.0-only
import math
import unittest

from lisa_tdi.equal_arm_noise import symmetric_noise_psd


class NoiseProjectionTests(unittest.TestCase):
    def test_covariance_eigenvalues_and_trace(self):
        for f in (1e-3,0.01,0.025,0.1):
            p = symmetric_noise_psd(f,8.3,1e-40,3e-41)
            self.assertAlmostEqual((p.xyz_auto-p.xyz_cross)/p.ae,1,delta=1e-12)
            self.assertAlmostEqual((p.xyz_auto+2*p.xyz_cross)/p.t,1,delta=1e-12)
            self.assertAlmostEqual((2*p.ae+p.t)/(3*p.xyz_auto),1,delta=1e-12)
            self.assertGreaterEqual(p.ae,0)
            self.assertGreaterEqual(p.t,0)

    def test_quarter_wave(self):
        p = symmetric_noise_psd(0.25,1,2,3)
        self.assertAlmostEqual(p.xyz_auto,128)
        self.assertAlmostEqual(p.xyz_cross,0,delta=1e-13)
        self.assertAlmostEqual(p.ae,128)
        self.assertAlmostEqual(p.t,128)

    def test_small_phase_no_cancellation(self):
        f = 1e-10
        x = 2*math.pi*f
        optical = symmetric_noise_psd(f,1,1,0)
        acceleration = symmetric_noise_psd(f,1,0,1)
        self.assertAlmostEqual(optical.t/(8*x**4),1,delta=1e-12)
        self.assertAlmostEqual(acceleration.t/(8*x**6),1,delta=1e-12)

    def test_invalid_and_zero_noise(self):
        self.assertEqual(symmetric_noise_psd(1,1,0,0).ae,0)
        for args in ((0,1,1,1),(1,0,1,1),(1,1,-1,1),(1,1,1,math.nan)):
            with self.assertRaises(ValueError):
                symmetric_noise_psd(*args)
