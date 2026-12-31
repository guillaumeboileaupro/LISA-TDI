# SPDX-License-Identifier: GPL-3.0-only
"""Locked lasers through the clock-corrected TDI, against nested equations."""
from dataclasses import replace
import importlib.util
from itertools import product
import os
import unittest

import numpy as np

from lisa_tdi.spectral_secondary import (SPLIT_CARRIER_CHANNELS,SPLIT_SIDEBAND_CHANNELS as P,
    BeatnoteDrift,LaserLocking,RangingError,SidebandCalibration,SplitCarrierCalibration)
from test_clock_correction import MOSAS,calibration,run
from test_compiled_response import AET,HAS_NATIVE,RATE,XYZ,observation
from test_ranging_error import error,modes

LASERS=np.array([p.startswith("laser") for p in P])
NAMES=[f"N{n}-{m}" for n,m in product(range(1,7),MOSAS)]


class TopologyTests(unittest.TestCase):
    def test_standard_topologies(self):
        self.assertEqual(LaserLocking.standard("N1-12").beams,
            ("cavity","distant","adjacent","distant","adjacent","adjacent"))
        seen=set()
        for name in NAMES:
            lock=LaserLocking.standard(name)
            self.assertEqual(lock.beams[MOSAS.index(name[3:])],"cavity")
            self.assertEqual(len(lock.locked),5)
            seen.add(lock.beams)
        self.assertEqual(len(seen),36)

    @unittest.skipIf(importlib.util.find_spec("lisainstrument") is None,"LISA Instrument not installed")
    def test_topologies_against_lisa_instrument(self):
        from lisainstrument.instru.instru_locking import init_lock
        for name in NAMES:
            reference=init_lock(name)[0]
            self.assertEqual(LaserLocking.standard(name).beams,tuple(reference[m] for m in MOSAS),name)

    def test_invalid_locking(self):
        for bad in (("cavity",)*5,("cavity",)*5+("self",),("distant",)*6,
                    ("cavity","distant","distant","distant","cavity","cavity")):
            with self.assertRaises(ValueError):LaserLocking(bad)
        for bad in ("N7-12","N1-11","N1","six"):
            with self.assertRaises(ValueError):LaserLocking.standard(bad)
        with self.assertRaises(ValueError):replace(calibration(),locking=("cavity",)*6)


class LaserLockingTests(unittest.TestCase):
    def setUp(self):
        if not HAS_NATIVE:
            if os.environ.get("LISA_TDI_REQUIRE_NATIVE")=="1":
                self.fail("both pinned native kernels required")
            self.skipTest("native kernels not installed")
        self.f=np.linspace(.001,.125,11)

    def test_all_primitives_against_nested_equations(self):
        rng=np.random.default_rng(41)
        # Large ranging errors stop the lasers from cancelling, so every
        # noise fed through the loops is tested at order one.
        base=SidebandCalibration(rng.uniform(-.3,.3,30),rng.uniform(.8,1.2,6),rng.uniform(.2,.5,6),
            ranging=RangingError(rng.uniform(-.5,.5,6),rng.uniform(-1e-3,1e-3,6),41.))
        drift=BeatnoteDrift(rng.uniform(-.01,.01,30),37.,True)
        factor=(rng.standard_normal((11,57,58))+1j*rng.standard_normal((11,57,58)))*1e-20
        csd=factor@factor.conj().transpose(0,2,1)
        seen=set()
        for name,generation,channels,d in (("N1-12",2,AET,None),("N2-31",1,XYZ,None),
                ("N4-23",2,XYZ,drift),("N5-13",2,AET,drift),("N6-32",1,AET,drift)):
            cal=replace(base,locking=LaserLocking.standard(name),drift=d)
            o=observation(channels)
            h=modes(o,self.f,generation,cal)
            ref=np.einsum("fia,fab,fjb->ij",h,csd,h.conj()).real
            got=run(o,self.f,factor,cal,generation=generation)
            e=error(got.covariance,ref)
            self.assertLess(e,3e-12)
            free=run(o,self.f,factor,replace(cal,locking=None),generation=generation)
            self.assertGreater(error(got.covariance,free.covariance),1e-3)
            seen|={got.response_sha256,free.response_sha256}
            block=run(o,self.f,factor,cal,generation=generation,block=((0,1),(1,2)))
            np.testing.assert_array_equal(block.covariance,got.covariance[block.row_slice,block.column_slice])
            print(f"laser locking {name}, TDI-{generation} {channels}: full-CSD error={e:.3e}")
        self.assertEqual(len(seen),10)

    def test_uncorrected_carriers(self):
        rng=np.random.default_rng(42)
        cal=SidebandCalibration((0.,)*30,rng.uniform(.8,1.2,6),(.3,)*6,
            ranging=RangingError(rng.uniform(-.5,.5,6)),locking=LaserLocking.standard("N3-21"))
        o=observation(AET);w=rng.uniform(.1,2.,(11,39))
        h=modes(o,self.f,2,cal)[:,:,:39]
        ref=np.einsum("fia,fa,fja->ij",h,w,h.conj()).real
        carrier=SplitCarrierCalibration(cal.clock_gains[:18],cal.optical_ratios,cal.ranging,cal.locking)
        got=run(o,self.f,w,carrier,channels=SPLIT_CARRIER_CHANNELS)
        self.assertLess(error(got.covariance,ref),3e-12)

    def test_exact_delays_hide_the_locking(self):
        """TDI cancels any laser signal, so the topology must not matter."""
        o=observation(AET);cal=calibration();static=np.zeros(6)
        w=np.tile((~LASERS)*1.,(11,1));w[:,LASERS]=1.
        free=run(o,self.f,w,cal,rate=static).covariance
        worst=max(error(run(o,self.f,w,replace(cal,locking=LaserLocking.standard(n)),rate=static).covariance,free)
                  for n in NAMES)
        self.assertLess(worst,1e-11)
        all_free=run(o,self.f,w,replace(cal,locking=LaserLocking(("cavity",)*6)))
        np.testing.assert_array_equal(all_free.covariance,run(o,self.f,w,cal).covariance)
        print(f"36 topologies, static arms: largest change={worst:.2e}")


if __name__=="__main__":
    unittest.main()
