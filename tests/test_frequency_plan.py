# SPDX-License-Identifier: GPL-3.0-only
"""Beatnotes of locked lasers against loop conditions and round trips."""
from dataclasses import replace
import unittest

import numpy as np

from lisa_tdi.frequency_plan import FrequencyPlan
from lisa_tdi.optical_links import LINKS
from lisa_tdi.retarded import TabulatedDelays
from lisa_tdi.spectral_secondary import LaserLocking

M = ("12","21","13","31","23","32")
NU = 2.816e14
KNOTS = np.arange(-1000.,1001.,250.)
A,B,C = np.array([8.1,8.2,8.3,8.4,8.5,8.6]),np.array([3.,2.9,-1.2,-1.3,.7,.8])*1e-8,np.array([1.,-2.,1.5,.5,-1.,2.])*1e-13
DELAYS = TabulatedDelays(KNOTS,A+B*KNOTS[:,None]+C*KNOTS[:,None]**2,B+2*C*KNOTS[:,None])
VALUES = np.array([8.,-8.7,-8.2,10.,9.,-8.5])*1e6
T = np.linspace(-300.,300.,7)


def plan(name):
    lock = LaserLocking.standard(name)
    return FrequencyPlan(lock,VALUES*[b != "cavity" for b in lock.beams],NU)


class FrequencyPlanTests(unittest.TestCase):
    def test_loops_and_round_trips(self):
        adjacent = [2,4,0,5,1,3]
        for name in [f"N{n}-{m}" for n in range(1,7) for m in M]:
            p = plan(name)
            local,sci,ref = p.beatnotes(DELAYS,T)
            for i,beam in enumerate(p.locking.beams):
                if beam == "cavity":
                    np.testing.assert_array_equal(local[:,i],0.)
                else:
                    np.testing.assert_allclose((sci if beam == "distant" else ref)[:,i],VALUES[i],rtol=1e-7 if beam=="distant" else 1e-14)
            np.testing.assert_allclose(ref,-ref[:,adjacent],atol=1e-6)
            # The two ends of an arm: light returned to its own laser.
            for i,m in enumerate(M):
                tau,rate = DELAYS.at(m[::-1],T)
                far = p.beatnotes(DELAYS,T-tau)[1][:,M.index(m[::-1])]
                back,rate2 = DELAYS.at(m,T-tau)
                own = p.beatnotes(DELAYS,T-tau-back)[0][:,i]
                k = (1-rate)*(1-rate2)
                expected = NU*(k-1)+k*own-local[:,i]
                np.testing.assert_allclose(sci[:,i]+(1-rate)*far,expected,atol=1e-3)

    def test_static_arms_follow_the_plan_only(self):
        still = TabulatedDelays(KNOTS,np.tile(A,(len(KNOTS),1)),np.zeros((len(KNOTS),6)))
        local,sci,ref = plan("N1-12").beatnotes(still,T)
        # 21 and 13 follow 12; 31 follows 13; 23 follows 21; 32 follows 31.
        v = dict(zip(M,VALUES))
        expected = {"12":0.,"21":-v["21"],"13":-v["13"],"31":-v["13"]-v["31"],"23":-v["21"]-v["23"],
            "32":-v["13"]-v["31"]-v["32"]}
        np.testing.assert_allclose(local,np.tile([expected[m] for m in M],(len(T),1)),atol=1e-6)

    def test_calibration(self):
        modulation = np.array([2.4,2.401,2.401,2.4,2.4,2.401])*1e9
        p = plan("N4-23")
        local,sci,ref = p.beatnotes(DELAYS,T)
        c = p.calibration(DELAYS,modulation,T[2],drift_span_s=100.)
        np.testing.assert_allclose(np.array(c.clock_gains[:18])*NU,np.concatenate((sci[2],ref[2],ref[2])),atol=1e-6)
        np.testing.assert_allclose(np.array(c.optical_ratios)-1,local[2]/NU,atol=1e-15)
        self.assertEqual(c.locking,p.locking)
        for i,m in enumerate(M):
            rate = DELAYS.at(m[::-1],T[2:3])[1][0]
            sideband = sci[2,i]+(1-rate)*modulation[M.index(m[::-1])]-modulation[i]
            self.assertAlmostEqual(c.clock_gains[18+i]*NU,sideband,delta=1e-5)
        later = p.calibration(DELAYS,modulation,T[2]+60.)
        predicted = np.array(c.clock_gains)+60*np.array(c.drift.clock_gain_rates)
        np.testing.assert_allclose(predicted,later.clock_gains,atol=1e-14)
        self.assertGreater(np.max(abs(np.array(c.clock_gains)-later.clock_gains)),1e-12)
        self.assertIsNone(later.drift)

    def test_invalid_input(self):
        p = plan("N1-12")
        for bad in (dict(locking=None),dict(beatnotes_hz=VALUES),dict(beatnotes_hz=VALUES[:5]),
                dict(beatnotes_hz=[0,np.nan,0,0,0,0]),dict(carrier_hz=0.),dict(carrier_hz=True)):
            with self.assertRaises(ValueError):replace(p,**bad)
        for bad in ([],[np.nan],[[0.]],0.,[1e9]):
            with self.assertRaises(ValueError):p.beatnotes(DELAYS,bad)
        with self.assertRaises(ValueError):p.beatnotes(None,T)
        with self.assertRaises(ValueError):p.calibration(DELAYS,np.zeros(6),0.)
        with self.assertRaises(ValueError):p.calibration(DELAYS,np.ones(6),0.,drift_span_s=0.)


if __name__ == "__main__":
    unittest.main()
