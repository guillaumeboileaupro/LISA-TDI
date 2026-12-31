# SPDX-License-Identifier: GPL-3.0-only
"""Onboard filtering before the clock-corrected TDI, against nested equations."""
from dataclasses import replace
import os
import unittest

import numpy as np

from lisa_tdi.spectral_secondary import (SPLIT_CARRIER_CHANNELS,SPLIT_SIDEBAND_CHANNELS as P,
    BeatnoteDrift,LaserLocking,OnboardFilter,RangingError,SidebandCalibration,SplitCarrierCalibration)
from test_clock_correction import calibration,run
from test_compiled_response import AET,HAS_NATIVE,RATE,XYZ,observation
from test_ranging_error import error,modes

LASERS=np.array([p.startswith("laser") for p in P])


class OnboardFilterTests(unittest.TestCase):
    def setUp(self):
        if not HAS_NATIVE:
            if os.environ.get("LISA_TDI_REQUIRE_NATIVE")=="1":
                self.fail("both pinned native kernels required")
            self.skipTest("native kernels not installed")
        self.f=np.linspace(.001,.125,11)

    def test_all_primitives_against_nested_equations(self):
        rng=np.random.default_rng(51)
        base=SidebandCalibration(rng.uniform(-.3,.3,30),rng.uniform(.8,1.2,6),rng.uniform(.2,.5,6))
        # Asymmetric and strongly coloured, with taps on both sides of zero.
        cal=replace(base,filtering=OnboardFilter((.5,-.3,.9,.2,-.4),1.7,2.3))
        ranging=RangingError(rng.uniform(-.5,.5,6),rng.uniform(-1e-3,1e-3,6),41.)
        locking=LaserLocking.standard("N4-23")
        factor=(rng.standard_normal((11,57,58))+1j*rng.standard_normal((11,57,58)))*1e-20
        csd=factor@factor.conj().transpose(0,2,1)
        for name,generation,channels,options in (("alone",1,XYZ,{}),("alone",2,AET,{}),
                ("with ranging error",2,XYZ,dict(ranging=ranging)),
                ("with ranging error and locking",2,AET,dict(ranging=ranging,locking=locking))):
            c=replace(cal,**options)
            o=observation(channels)
            h=modes(o,self.f,generation,c)
            ref=np.einsum("fia,fab,fjb->ij",h,csd,h.conj()).real
            got=run(o,self.f,factor,c,generation=generation)
            e=error(got.covariance,ref)
            self.assertLess(e,3e-12)
            free=run(o,self.f,factor,replace(c,filtering=None),generation=generation)
            self.assertGreater(error(got.covariance,free.covariance),1e-2)
            self.assertNotEqual(got.response_sha256,free.response_sha256)
            block=run(o,self.f,factor,c,generation=generation,block=((0,1),(1,2)))
            np.testing.assert_array_equal(block.covariance,got.covariance[block.row_slice,block.column_slice])
            print(f"onboard filter {name}, TDI-{generation} {channels}: full-CSD error={e:.3e}")

    def test_laser_residual_against_nested_equations(self):
        # Exact ranging: only the Doppler shift inside the filter is left, so
        # this isolates it from every other noise.
        o=observation(XYZ);slow=RATE
        cal=replace(calibration(),filtering=OnboardFilter((.25,.5,.25),2.,0.))
        w=np.tile(LASERS*1.,(11,1))
        h=modes(o,self.f,2,cal)
        ref=np.einsum("fia,fa,fja->ij",h,w,h.conj()).real
        got=run(o,self.f,w,cal,rate=slow).covariance
        unfiltered=run(o,self.f,w,calibration(),rate=slow).covariance
        self.assertGreater(np.max(np.diag(ref)),10*np.max(np.diag(unfiltered)))
        self.assertLess(np.max(abs(got-ref)),1e-13*np.sqrt(np.max(np.diag(ref))))

    def test_flat_filter_and_static_arms(self):
        o=observation(AET);rng=np.random.default_rng(52)
        w=rng.uniform(.1,2.,(11,57));w[:,:6]=0.
        cal=calibration()
        plain=run(o,self.f,w,cal).covariance
        unit=run(o,self.f,w,replace(cal,filtering=OnboardFilter((1.,),1.))).covariance
        self.assertLess(error(unit,plain),1e-13)
        # Static arms: the filter commutes with TDI and only scales each mode.
        h=OnboardFilter((.25,.5,.25),2.,2.);static=np.zeros(6)
        w[:,:6]=1.
        got=run(o,self.f,w,replace(cal,filtering=h),rate=static).covariance
        scaled=run(o,self.f,w*abs(h.gain(self.f)[:,None])**2,cal,rate=static).covariance
        self.assertLess(error(got,scaled),1e-12)

    def test_folded_noise_against_nested_equations(self):
        rng=np.random.default_rng(54)
        base=SidebandCalibration(rng.uniform(-.3,.3,30),rng.uniform(.8,1.2,6),rng.uniform(.2,.5,6))
        factor=(rng.standard_normal((11,57,58))+1j*rng.standard_normal((11,57,58)))*1e-20
        csd=factor@factor.conj().transpose(0,2,1)
        seen=set()
        for alias,channels,options in ((1,XYZ,{}),(-1,AET,{}),(-2,AET,dict(locking=LaserLocking.standard("N4-23"),
                ranging=RangingError(rng.uniform(-.5,.5,6),rng.uniform(-1e-3,1e-3,6),41.)))):
            # Folded bands: 0.25 Hz telemetry of the 4 s fixture grid.
            c=replace(base,filtering=OnboardFilter((.5,-.3,.9,.2),1.7,2.3,.25,alias),**options)
            o=observation(channels)
            h=modes(o,self.f,2,c)
            ref=np.einsum("fia,fab,fjb->ij",h,csd,h.conj()).real
            got=run(o,self.f,factor,c)
            e=error(got.covariance,ref)
            self.assertLess(e,3e-12)
            seen.add(got.response_sha256)
            print(f"folded band {alias:+d}, TDI-2 {channels}: full-CSD error={e:.3e}")
        self.assertEqual(len(seen),3)

    def test_folding_rule_on_samples(self):
        # Sample received light at 4 Hz, then interpolate between samples:
        # the folded signal advances at f, its light time phase at f + 4 Hz.
        rate=4.;tau=lambda t:8.3+1e-8*t
        n=np.arange(-400,401);t=n/rate
        inside=np.array([-7.137,-.061,3.3333,11.02])
        for f,alias in ((.03,1),(.071,-1),(.05,-2)):
            nu=f+alias*rate
            light=lambda u:np.exp(2j*np.pi*nu*(u-tau(u)))
            got=[]
            for u in inside:
                x=rate*u-n
                w=np.sinc(x)*np.i0(12*np.sqrt(np.clip(1-(x/300)**2,0,None)))/np.i0(12.)*(abs(x)<300)
                got.append(w@light(t))
            want=np.exp(-2j*np.pi*alias*rate*inside)*light(inside)
            self.assertLess(np.max(abs(got-want)),1e-6)

    def test_carriers_and_invalid_input(self):
        rng=np.random.default_rng(53)
        h=OnboardFilter((.5,-.3,.9),1.7,.4)
        cal=SidebandCalibration((0.,)*30,rng.uniform(.8,1.2,6),(.3,)*6,filtering=h)
        o=observation(AET);w=rng.uniform(.1,2.,(11,39))
        m=modes(o,self.f,2,cal)[:,:,:39]
        ref=np.einsum("fia,fa,fja->ij",m,w,m.conj()).real
        carrier=SplitCarrierCalibration(cal.clock_gains[:18],cal.optical_ratios,filtering=h)
        self.assertLess(error(run(o,self.f,w,carrier,channels=SPLIT_CARRIER_CHANNELS).covariance,ref),3e-12)
        for bad in (((),1.),((np.nan,),1.),((1.,),0.),((1.,),1.,np.inf),(((1.,),),1.)):
            with self.assertRaises(ValueError):OnboardFilter(*bad)
        for bad in ((None,1),(4.,.5),(0.,0),(np.inf,1)):
            with self.assertRaises(ValueError):OnboardFilter((1.,),1.,0.,*bad)
        with self.assertRaises(ValueError):replace(cal,filtering=(1.,))
        with self.assertRaises(ValueError):replace(cal,drift=BeatnoteDrift((0.,)*30,0.,True))
        # Too long for the arm rates: refused instead of inaccurate.
        with self.assertRaises(ValueError):
            run(o,self.f,np.ones((11,57)),replace(cal,filtering=OnboardFilter((1.,),1.,1e3)))


if __name__=="__main__":
    unittest.main()
