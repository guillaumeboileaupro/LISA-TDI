# SPDX-License-Identifier: GPL-3.0-only
import unittest
import numpy as np
from gw_core.contracts import FrequencyAxis
from lisa_tdi.reference_noise import reference_aet_noise
from lisa_tdi.equal_arm_noise import symmetric_noise_psd


class ReferenceNoiseTests(unittest.TestCase):
    def test_reference_transfer(self):
        f = FrequencyAxis((1e-4, 1e-3))
        p = reference_aet_noise(f, 8.3, [0., 0.], [1e-40, 2e-40])
        n = symmetric_noise_psd(1e-3, 8.3, 0., 2e-40)
        np.testing.assert_allclose(p.values[1]/n.ae, np.diag([1, 1, n.t/n.ae]), atol=1e-14)
        q = reference_aet_noise(f, 8.3, [0., 0.], [2e-40, 4e-40])
        np.testing.assert_allclose(q.values / np.max(p.values.real), 2*p.values/np.max(p.values.real))
