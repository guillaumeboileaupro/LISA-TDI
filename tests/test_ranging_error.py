# SPDX-License-Identifier: GPL-3.0-only
"""Processing with imperfect delays against nested equations."""
from dataclasses import replace
import os
import unittest

import numpy as np

from lisa_tdi.spectral_secondary import (SPLIT_CARRIER_CHANNELS,SPLIT_SIDEBAND_CHANNELS as P,
    BeatnoteDrift,RangingError,SidebandCalibration,SplitCarrierCalibration,spectral_covariance_band)
from test_clock_correction import BUDGET,calibration,nested,run
from test_compiled_response import AET,BASIS,HAS_NATIVE,RATE,XYZ,fourier_operator,observation,table

LASERS=np.array([p.startswith("laser") for p in P])


def modes(o,f,generation,cal):
    t=(o.first_sample_index+np.arange(o.geometry.used_samples))*4.
    h=np.stack([nested(v,t,generation,RATE,cal) for v in f])
    if o.channels==AET:
        h=np.einsum("ab,ftbc->ftac",BASIS,h)
    return np.einsum("it,fta->fia",fourier_operator(o),h.reshape(len(f),-1,57))


def error(got,ref):
    sd=np.sqrt(np.diag(ref))
    return np.max(abs(got-ref)/sd[:,None]/sd)


class RangingErrorTests(unittest.TestCase):
    def setUp(self):
        if not HAS_NATIVE:
            if os.environ.get("LISA_TDI_REQUIRE_NATIVE")=="1":
                self.fail("both pinned native kernels required")
            self.skipTest("native kernels not installed")
        self.f=np.linspace(.001,.125,11)

    def test_all_primitives_against_nested_equations(self):
        rng=np.random.default_rng(31)
        # Exaggerated, distinct errors: a delay of the wrong kind or on the
        # wrong link changes the result at order one.
        ranging=RangingError(rng.uniform(-.5,.5,6),rng.uniform(-1e-3,1e-3,6),41.)
        constant=SidebandCalibration(rng.uniform(-.3,.3,30),rng.uniform(.8,1.2,6),rng.uniform(.2,.5,6))
        factor=(rng.standard_normal((11,57,58))+1j*rng.standard_normal((11,57,58)))*1e-20
        csd=factor@factor.conj().transpose(0,2,1)
        drift=BeatnoteDrift(rng.uniform(-.01,.01,30),37.,True)
        for name,cal in (("constant",constant),("drifting",replace(constant,drift=drift))):
            cal=replace(cal,ranging=ranging)
            for generation in (1,2):
                for channels in (XYZ,AET):
                    o=observation(channels)
                    h=modes(o,self.f,generation,cal)
                    ref=np.einsum("fia,fab,fjb->ij",h,csd,h.conj()).real
                    got=run(o,self.f,factor,cal,generation=generation)
                    e=error(got.covariance,ref)
                    self.assertLess(e,3e-12)
                    print(f"ranging error, {name} beatnotes, TDI-{generation} {channels}: full-CSD error={e:.3e}")
            exact=run(o,self.f,factor,replace(cal,ranging=None))
            self.assertGreater(error(got.covariance,exact.covariance),1e-2)
            self.assertNotEqual(got.response_sha256,exact.response_sha256)
            block=run(o,self.f,factor,cal,block=((0,1),(1,2)))
            np.testing.assert_array_equal(block.covariance,got.covariance[block.row_slice,block.column_slice])
            band=spectral_covariance_band(o,table(RATE),self.f,factor,calibration=cal,primitive_channels=P,
                bandwidth=1,workers=2,grid_zero_s=0.,generation=2,model_id="affine sidebands",
                spectral_measure_id="synthetic",**BUDGET)
            self.assertEqual(band.response_sha256,got.response_sha256)

    def test_uncorrected_carriers(self):
        # Without beatnotes the clock correction has nothing to weight, so
        # the first 39 columns of the nested model are the carrier model.
        rng=np.random.default_rng(32)
        cal=SidebandCalibration((0.,)*30,rng.uniform(.8,1.2,6),(.3,)*6,
            ranging=RangingError(rng.uniform(-.5,.5,6),rng.uniform(-1e-3,1e-3,6),41.))
        o=observation(AET);w=rng.uniform(.1,2.,(11,39))
        h=modes(o,self.f,2,cal)[:,:,:39]
        ref=np.einsum("fia,fa,fja->ij",h,w,h.conj()).real
        carrier=SplitCarrierCalibration(cal.clock_gains[:18],cal.optical_ratios,cal.ranging)
        got=run(o,self.f,w,carrier,channels=SPLIT_CARRIER_CHANNELS)
        self.assertLess(error(got.covariance,ref),3e-12)

    def test_laser_residual_is_linear_in_each_bias(self):
        o=observation(XYZ);w=np.tile(LASERS*1.,(11,1))
        # Arm rates near 1e-7, so that flexing does not hide the bias.
        slow=RATE*1e-3
        def cov(biases):
            return run(o,self.f,w,replace(calibration(),ranging=RangingError(biases)),rate=slow).covariance
        floor=run(o,self.f,w,calibration(),rate=slow).covariance
        exact=np.max(np.diag(floor))
        unit=np.eye(6)*1e-6
        total=np.zeros_like(cov(unit[0]))
        for b in unit:
            one=cov(b)
            self.assertGreater(np.max(np.diag(one)),100*exact)
            # Average over both signs removes the interference with the
            # flexing residual left by exact delays.
            total+=(one+cov(-b))/2
        ten=cov(unit[0]*10)
        self.assertAlmostEqual(np.max(np.diag(ten))/np.max(np.diag(cov(unit[0]))),100.,delta=5.)
        # Independent random signs: variances of the six links add up. All 64
        # sign choices give the exact expectation.
        signs=np.array(np.meshgrid(*[(-1,1)]*6)).reshape(6,-1).T
        mean=np.mean([cov(1e-6*s) for s in signs],axis=0)
        # Each of the six single-link terms also contains the floor once.
        self.assertLess(np.max(abs(mean-(total-5*floor)))/np.max(np.diag(mean)),1e-5)

    def test_zero_error_and_invalid_input(self):
        o=observation(AET);w=np.tile((~LASERS)*1.,(11,1));cal=calibration()
        zero=run(o,self.f,w,replace(cal,ranging=RangingError((0.,)*6)))
        self.assertLess(error(zero.covariance,run(o,self.f,w,cal).covariance),1e-13)
        for bad in (((0.,)*5,),((np.nan,)*6,),((0.,)*6,(0.,)*3),((0.,)*6,(0.,)*6,np.inf)):
            with self.assertRaises(ValueError):RangingError(*bad)
        with self.assertRaises(ValueError):replace(cal,ranging=(0.,)*6)
        with self.assertRaises(ValueError):run(o,self.f,w,replace(cal,ranging=RangingError((-9.,)*6)))


if __name__=="__main__":
    unittest.main()
