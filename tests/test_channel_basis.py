# SPDX-License-Identifier: GPL-3.0-only
import unittest

import numpy as np

from gw_core.contracts import FrequencyAxis
from gw_core.spectral_matrix import SpectralMatrix
from lisa_tdi.channel_basis import aet_to_xyz, xyz_to_aet, xyz_to_aet_matrix
from lisa_tdi.equal_arm_noise import symmetric_noise_psd


class ChannelBasisTests(unittest.TestCase):
    def test_orthonormality(self):
        w = xyz_to_aet_matrix()
        np.testing.assert_allclose(w @ w.T, np.eye(3), atol=1e-15)

    def test_complex_cross_phase_and_roundtrip(self):
        x = np.array([1+2j, 3-1j, -2+4j])
        c = np.outer(x, x.conj())+np.diag([0.3, 0.9, 0.1])
        spectrum = SpectralMatrix(FrequencyAxis((0.01,)), ("X", "Y", "Z"),
                                  "fractional_length", c[None]*1e-42)
        transformed = xyz_to_aet(spectrum)
        v = np.array([(2*x[0]-x[1]-x[2])/np.sqrt(6),
                      (x[2]-x[1])/np.sqrt(2), x.sum()/np.sqrt(3)])
        w = xyz_to_aet_matrix()
        expected = np.outer(v, v.conj()) + w @ np.diag([0.3, 0.9, 0.1]) @ w.T
        np.testing.assert_allclose(transformed.values[0], expected*1e-42,
                                   rtol=1e-14, atol=1e-55)
        self.assertNotEqual(transformed.values[0, 0, 1].imag, 0)
        np.testing.assert_allclose(aet_to_xyz(transformed).values, spectrum.values,
                                   rtol=1e-14, atol=1e-55)
        with self.assertRaises(ValueError):
            xyz_to_aet(transformed)

    def test_equal_arm_eigenvalues_and_low_frequency_null(self):
        for frequency in (1e-5, 1e-4, 0.01, 0.04):
            noise = symmetric_noise_psd(frequency, 8.3, 2e-42, 3e-42)
            c = np.full((3, 3), noise.xyz_cross)
            np.fill_diagonal(c, noise.xyz_auto)
            spec = SpectralMatrix(FrequencyAxis((frequency,)), ("X", "Y", "Z"),
                                  "fractional_length", c[None])
            expected = np.diag([noise.ae, noise.ae, noise.t])
            np.testing.assert_allclose(xyz_to_aet(spec).values[0], expected,
                                       rtol=1e-12, atol=noise.ae*1e-14)
            if frequency == 1e-5:
                self.assertLess(noise.t/noise.ae, 1e-6)

    def test_welch_commutes_with_basis_change(self):
        from gw_core.contracts import SampleAxis
        from gw_core.spectral_matrix import welch_matrix
        data = np.random.default_rng(42).normal(size=(128, 3))
        axis = SampleAxis(8., len(data))
        xyz = welch_matrix(data, axis, ("X", "Y", "Z"), "fractional_length",
                           segment_samples=32).spectrum
        aet = welch_matrix(data@xyz_to_aet_matrix().T, axis, ("A", "E", "T"),
                           "fractional_length", segment_samples=32).spectrum
        np.testing.assert_allclose(xyz_to_aet(xyz).values, aet.values,
                                   rtol=1e-12, atol=1e-15)
