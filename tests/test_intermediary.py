# SPDX-License-Identifier: GPL-3.0-only
import unittest
import numpy as np
from lisa_tdi.intermediary import MOSAS, eta_links
from lisa_tdi.optical_links import LINKS
from lisa_tdi.retarded import TabulatedDelays

T = np.array([-50.,500.])
RATE = np.array([1e-3,-2e-3,3e-3,1.5e-3,-1e-3,2e-3])
DELAYS = TabulatedDelays(T,np.array([8.2,8.3,8.4,8.5,8.6,8.7])+T[:,None]*RATE,np.tile(RATE,(2,1)))
DT,START,N = .25,3.,1200
TIMES = START+DT*np.arange(N)
# One smooth tone per MOSA.
TONE = {m:(.01*(k+1),.3*k) for k,m in enumerate(MOSAS)}


def tone(mosa,t):
    f,phase = TONE[mosa]
    return np.sin(2*np.pi*f*t+phase)


def delayed(receiver,mosa):
    tau,rate = DELAYS.at(receiver[::-1],TIMES)
    return (1-rate)*tone(mosa,TIMES-tau)


def adjacent(mosa):
    return mosa[0]+str(6-int(mosa[0])-int(mosa[1]))


def eta(sci,ref,tmi):
    return eta_links(sci,ref,tmi,start_s=START,cadence_s=DT,delays=DELAYS)


class IntermediaryTest(unittest.TestCase):
    def test_lasers_reduce_to_one_per_spacecraft(self):
        sci = np.stack([delayed(m,m[::-1])-tone(m,TIMES) for m in MOSAS],axis=1)
        ref = np.stack([tone(adjacent(m),TIMES)-tone(m,TIMES) for m in MOSAS],axis=1)
        y,ok = eta(sci,ref,ref)
        kept = {"1":"12","2":"23","3":"31"}
        for k,link in enumerate(LINKS):
            expected = delayed(link[::-1],kept[link[0]])-tone(kept[link[1]],TIMES)
            self.assertGreater(ok[:,k].sum(),N-60)
            np.testing.assert_allclose(y[ok[:,k],k],expected[ok[:,k]],rtol=0,atol=1e-12)

    def test_test_masses_enter_at_both_ends(self):
        zero = np.zeros((N,6))
        y,ok = eta(zero,zero,-2*np.stack([tone(m,TIMES) for m in MOSAS],axis=1))
        for k,link in enumerate(LINKS):
            expected = tone(link[::-1],TIMES)+delayed(link[::-1],link)
            np.testing.assert_allclose(y[ok[:,k],k],expected[ok[:,k]],rtol=0,atol=1e-12)

    def test_edges_and_invalid_inputs(self):
        x = np.ones((N,6))
        y,ok = eta(x,x,x)
        self.assertFalse(ok[0].any())
        self.assertTrue(np.isnan(y[~ok]).all() and np.isfinite(y[ok]).all())
        for bad in (x[:,:5],x[:10],x*np.nan,x*1j):
            with self.assertRaises(ValueError):
                eta(bad,bad,bad)
        with self.assertRaises(ValueError):
            eta_links(x,x,x,start_s=0.,cadence_s=DT,delays=DELAYS,degree=14)


if __name__=="__main__":
    unittest.main()
