# SPDX-License-Identifier: GPL-3.0-only
import unittest

import numpy as np

from gw_core.contracts import FrequencyAxis
from gw_core.spectral_matrix import SpectralMatrix
from lisa_tdi.channel_basis import xyz_to_aet
from lisa_tdi.equal_arm_noise import symmetric_noise_psd
from lisa_tdi.optical_links import LINKS, optical_xyz_covariance, optical_xyz_transfer


class OpticalLinksTests(unittest.TestCase):
    def test_equal_independent_links_match_analytic_reference(self):
        axis = FrequencyAxis((1e-6, 1e-3, 8e-3, 1.8e-2))
        power = 3.6e-41
        c = SpectralMatrix(axis, LINKS, "normalized_path_length",
                           np.broadcast_to(np.eye(6) * power, (4, 6, 6)))
        xyz = optical_xyz_covariance(c, 8.3)
        aet = xyz_to_aet(xyz)
        for k, f in enumerate(axis.frequencies_hz):
            expected = symmetric_noise_psd(f, 8.3, power, 0)
            matrix = np.full((3, 3), expected.xyz_cross)
            np.fill_diagonal(matrix, expected.xyz_auto)
            np.testing.assert_allclose(xyz.values[k], matrix, rtol=2e-14)
            # Tiny T from cancellation of nearly equal XYZ entries: absolute
            # tolerance is relative to the larger A/E power at this bin.
            np.testing.assert_allclose(aet.values[k],
                np.diag((expected.ae, expected.ae, expected.t)),
                rtol=2e-14, atol=2e-15 * expected.ae)

    def test_rank_one_correlation_and_phase(self):
        axis = FrequencyAxis((0., 0.007, 0.017))
        mode = np.array([1., 2j, -1j, 0.5, 0.2j, 3.])
        c = np.outer(mode, mode.conj())
        links = SpectralMatrix(axis, LINKS, "normalized_path_length",
                               np.broadcast_to(c, (3, 6, 6)))
        result = optical_xyz_covariance(links, 8.)
        for k, f in enumerate(axis.frequencies_hz):
            d = np.exp(-2j * np.pi * f * 8.)
            a, b, q, r, s, t = mode
            x = (1-d*d) * np.array([r+d*q-b-d*a, a+d*b-t-d*s, s+d*t-q-d*r])
            np.testing.assert_allclose(result.values[k], np.outer(x, x.conj()),
                                       rtol=3e-14, atol=1e-14)
        np.testing.assert_array_equal(result.values[0], 0.)

    def test_invalid_contracts(self):
        axis = FrequencyAxis((0.001,))
        with self.assertRaises(ValueError):
            optical_xyz_transfer(axis, 0)
        links = SpectralMatrix(axis, LINKS[::-1], "normalized_path_length",
                               np.eye(6)[None, :, :])
        with self.assertRaises(ValueError):
            optical_xyz_covariance(links, 8.)
