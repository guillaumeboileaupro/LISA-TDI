# SPDX-License-Identifier: GPL-3.0-only
import unittest

import numpy as np

from gw_core.contracts import FrequencyAxis
from gw_core.spectral_matrix import SpectralMatrix
from lisa_tdi.optical_links import LINKS
from lisa_tdi.secondary_noise import secondary_xyz_covariance


class TestSecondaryNoise(unittest.TestCase):
    def test_analytic_symmetric_xyz(self):
        f = np.array([.0001, .001, .01, .03])
        tau = 8.33
        x = 2*np.pi*f*tau
        tm, oms = 2e-42, 3e-42
        c = np.zeros((len(f), 6, 6), complex)
        for i, link in enumerate(LINKS):
            c[:, i, i] = oms+2*tm
            c[:, i, LINKS.index(link[::-1])] = 2*np.cos(x)*tm
        links = SpectralMatrix(FrequencyAxis(tuple(f)), LINKS, "fractional_frequency", c)
        first = secondary_xyz_covariance(links, tau, generation=1)
        auto = 4*np.sin(x)**2*(4*oms+8*(1+np.cos(x)**2)*tm)
        cross = -4*np.sin(x)**2*np.cos(x)*(2*oms+8*tm)
        for i in range(3):
            np.testing.assert_allclose(first.values[:, i, i], auto, rtol=1e-12, atol=0)
            np.testing.assert_allclose(first.values[:, i, (i+1)%3], cross, rtol=1e-12, atol=1e-57)
        second = secondary_xyz_covariance(links, tau, generation=2)
        np.testing.assert_allclose(second.values,
                                   first.values*(4*np.sin(2*x)**2)[:, None, None],
                                   rtol=1e-12, atol=1e-57)
        with self.assertRaises(ValueError):
            secondary_xyz_covariance(links, tau, generation=3)
