# SPDX-License-Identifier: GPL-3.0-only
"""Transient detectability and biases against direct likelihood maximization."""
import unittest

import numpy as np

from lisa_tdi.transient_bias import WhitenedCovariance


class TransientBiasTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        n = 24
        self.scale = np.exp(rng.uniform(-3,3,n))*1e-20
        def part(rank):
            a = rng.normal(size=(n,rank));return a@a.T*self.scale[:,None]*self.scale
        self.parts = [part(30),part(30)]
        self.c = sum(self.parts)+.1*np.diag(self.scale**2)
        self.h = rng.normal(size=n)*self.scale
        self.s = rng.normal(size=n)*self.scale
        self.w = WhitenedCovariance(self.c)

    def test_snr_and_amplitude(self):
        k = np.diag(1/self.scale)
        inverse = k@np.linalg.inv(k@self.c@k)@k
        self.assertAlmostEqual(self.w.snr(self.h)/np.sqrt(self.h@inverse@self.h),1.,delta=1e-9)
        expected = self.s@inverse@self.h/np.sqrt(self.s@inverse@self.s)
        self.assertAlmostEqual(self.w.amplitude_bias(self.h,self.s),expected,delta=1e-9)
        self.assertLessEqual(abs(expected),self.w.snr(self.h))
        self.assertAlmostEqual(self.w.amplitude_bias(self.h,3*self.h),self.w.snr(self.h),delta=1e-9)
        # Coordinates may be recombined freely, for instance XYZ to AET.
        m = np.random.default_rng(6).normal(size=self.c.shape)
        self.assertAlmostEqual(WhitenedCovariance(m@self.c@m.T).snr(m@self.h)/self.w.snr(self.h),1.,delta=1e-6)

    def test_overall_level_closed_form(self):
        n,rho = len(self.h),self.w.snr(self.h)
        b = self.w.noise_level_bias(self.h,[self.c])
        self.assertAlmostEqual(b.shift[0]*n/rho**2,1.,delta=1e-9)
        self.assertAlmostEqual(b.sigma[0],np.sqrt(2/n),delta=1e-9)
        self.assertAlmostEqual(b.ratio[0]/(rho**2/np.sqrt(2*n)),1.,delta=1e-9)

    def test_joint_levels_against_likelihood_maximum(self):
        """Maximize the noise-averaged likelihood of data holding the transient."""
        k = 1/self.scale
        unit = lambda m:m*k[:,None]*k
        parts = [unit(p) for p in self.parts];rest = unit(self.c)-sum(parts)
        small = 1e-2*self.h
        data = unit(self.c+np.outer(small,small))
        theta = np.zeros(2)
        for _ in range(30):
            c = rest+sum((1+t)*p for t,p in zip(theta,parts))
            inverse = np.linalg.inv(c)
            gradient = np.array([np.sum(inverse@p@inverse*(data-c))/2 for p in parts])
            fisher = np.array([[np.trace(inverse@p@inverse@q)/2 for q in parts] for p in parts])
            theta += np.linalg.solve(fisher,gradient)
        b = self.w.noise_level_bias(small,self.parts)
        np.testing.assert_allclose(b.shift,theta,rtol=2e-3)
        np.testing.assert_allclose(b.sigma,np.sqrt(np.diag(np.linalg.inv(fisher))),rtol=1e-3)
        np.testing.assert_allclose(self.w.noise_level_bias(10*small,self.parts).ratio,100*b.ratio,rtol=1e-9)

    def test_invalid_input(self):
        for bad in (np.ones(3),np.ones((2,3)),-self.c,np.full((2,2),np.nan),np.ones((2,2)),
                np.array([[1.,.5],[.2,1.]]),np.eye(2,dtype=complex)):
            with self.assertRaises(ValueError):WhitenedCovariance(bad)
        for bad in (self.h[:-1],self.h*np.nan,self.h*1j):
            with self.assertRaises(ValueError):self.w.snr(bad)
        with self.assertRaises(ValueError):self.w.amplitude_bias(self.h,0*self.h)
        for bad in ([],[np.eye(2)],[self.c,self.c],[0*self.c]):
            with self.assertRaises(ValueError):self.w.noise_level_bias(self.h,bad)


if __name__ == "__main__":
    unittest.main()
