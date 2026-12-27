# SPDX-License-Identifier: GPL-3.0-only
import unittest

from lisa_tdi.delay import integer_delay


class DelayTests(unittest.TestCase):
    def test_reference_delay(self):
        self.assertEqual(list(integer_delay(iter([1., 2., 3., 4.]), 2, fill=-1.)), [-1., -1., 1., 2.])

    def test_zero_and_long_delay(self):
        self.assertEqual(list(integer_delay([1., 2.], 0)), [1., 2.])
        self.assertEqual(list(integer_delay([1., 2.], 4)), [0., 0.])

    def test_invalid_delay(self):
        with self.assertRaises(ValueError):
            list(integer_delay([1.], -1))
