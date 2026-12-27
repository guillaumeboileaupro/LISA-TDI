# SPDX-License-Identifier: GPL-3.0-only
import math
import unittest
from lisa_tdi.response_reference import foreground_study_2021_response


class ResponseTests(unittest.TestCase):
    def test_equation_and_limits(self):
        for x in (1e-4,0.5,1.0,2.0,100):
            self.assertAlmostEqual(foreground_study_2021_response(x/(2*math.pi),1),
                                   0.3*x*x/(1+0.6*x*x))
        self.assertAlmostEqual(foreground_study_2021_response(1e-8,1)/(0.3*(2*math.pi*1e-8)**2),1)
        self.assertAlmostEqual(foreground_study_2021_response(1e8,1),0.5)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            foreground_study_2021_response(1,0)
