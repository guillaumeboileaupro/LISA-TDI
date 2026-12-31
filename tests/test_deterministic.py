# SPDX-License-Identifier: GPL-3.0-only
"""Waveforms of single primitives through TDI, against nested equations."""
from dataclasses import replace
import os
import unittest

import numpy as np

from lisa_tdi.deterministic import tdi_signal
from lisa_tdi.spectral_secondary import (SPLIT_SIDEBAND_CHANNELS as P,BeatnoteDrift,LaserLocking,
    OnboardFilter,RangingError,SidebandCalibration,SplitCarrierCalibration)
from test_clock_correction import calibration,nested
from test_compiled_response import AET,BASIS,HAS_NATIVE,RATE,XYZ,table

GRID=dict(start_s=80.,cadence_s=4.,count=16,max_paths=1_000_000)
STEP=lambda t:np.where(t>150.,-np.expm1(-(np.maximum(t,150.)-150.)/10.),0.)


class DeterministicTests(unittest.TestCase):
    def setUp(self):
        if not HAS_NATIVE:
            if os.environ.get("LISA_TDI_REQUIRE_NATIVE")=="1":
                self.fail("both pinned native kernels required")
            self.skipTest("native kernels not installed")

    def test_every_primitive_against_nested_equations(self):
        rng=np.random.default_rng(71)
        base=SidebandCalibration(rng.uniform(-.3,.3,30),rng.uniform(.8,1.2,6),rng.uniform(.2,.5,6))
        ranging=RangingError(rng.uniform(-.5,.5,6),rng.uniform(-1e-3,1e-3,6),41.)
        locking=LaserLocking.standard("N4-23")
        t=GRID["start_s"]+GRID["cadence_s"]*np.arange(GRID["count"]);f=.043
        for name,generation,options in (("plain",1,{}),("plain",2,{}),
                ("ranging, locking and drift",2,dict(ranging=ranging,locking=locking,
                    drift=BeatnoteDrift(rng.uniform(-.01,.01,30),37.,True))),
                ("ranging, locking and filter",2,dict(ranging=ranging,locking=locking,
                    filtering=OnboardFilter((.5,-.3,.9,.2),1.7,2.3)))):
            cal=replace(base,**options)
            want=nested(f,t,generation,RATE,cal).real
            worst=0.
            for d,p in enumerate(P):
                got=tdi_signal({p:lambda u:np.cos(2*np.pi*f*u)},table(RATE),cal,generation=generation,channels=XYZ,**GRID)
                worst=max(worst,np.max(abs(got-want[:,:,d])))
            self.assertLess(worst,1e-12)
            print(f"waveforms of 57 primitives, {name}, TDI-{generation}: largest error={worst:.1e}")
        got=tdi_signal({p:lambda u:np.cos(2*np.pi*f*u) for p in P},table(RATE),cal,**GRID)
        np.testing.assert_allclose(got,want.sum(2)@BASIS.T,atol=1e-11)

    def test_transient_signals(self):
        cal=calibration();delays=table(np.zeros(6))
        grid=GRID|dict(count=60)
        run=lambda p,c=cal,d=delays,**k:tdi_signal({p:STEP},d,c,**(grid|k))
        mass=run("tm_12")
        t=grid["start_s"]+grid["cadence_s"]*np.arange(60)
        self.assertTrue(np.all(mass[t<=150.]==0))
        self.assertGreater(np.max(abs(mass)),.1)
        # A constant velocity leaves nothing once all delays have seen it.
        self.assertLess(np.max(abs(run("tm_12",start_s=700.))),1e-11)
        for laser in ("laser_12","laser_23","laser_31"):
            self.assertLess(np.max(abs(run(laser))),1e-13)
        # Locked or not, a source laser cancels, and so does loop readout.
        locked=replace(cal,locking=LaserLocking.standard("N1-12"))
        self.assertLess(np.max(abs(run("laser_12",locked))),1e-13)
        np.testing.assert_allclose(run("oms_sci_21",locked),run("oms_sci_21"),atol=1e-13)

    def test_invalid_input(self):
        cal=calibration();one=np.ones_like;d=table(RATE)
        with self.assertRaises(MemoryError):tdi_signal({"tm_12":one},d,cal,**(GRID|dict(max_paths=3)))
        for signals in ({},{"tm_11":one},{"tm_12":1.},{"tm_12":lambda t:t*np.nan},{"tm_12":lambda t:1.},[one]):
            with self.assertRaises(ValueError):tdi_signal(signals,d,cal,**GRID)
        for bad in (dict(count=0),dict(generation=3),dict(cadence_s=0.),dict(channels=("A",)),dict(start_s=1e9)):
            with self.assertRaises(ValueError):tdi_signal({"tm_12":one},d,cal,**(GRID|bad))
        with self.assertRaises(ValueError):tdi_signal({"tm_12":one},d,None,**GRID)
        alias=replace(cal,filtering=OnboardFilter((1.,),1.,0.,4.,1))
        with self.assertRaises(ValueError):tdi_signal({"tm_12":one},d,alias,**GRID)
        carrier=SplitCarrierCalibration(cal.clock_gains[:18],cal.optical_ratios)
        self.assertEqual(tdi_signal({"tm_12":one},d,carrier,**GRID).shape,(16,3))
        with self.assertRaises(ValueError):tdi_signal({"modulation_12":one},d,carrier,**GRID)


if __name__=="__main__":
    unittest.main()
