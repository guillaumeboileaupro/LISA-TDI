# SPDX-License-Identifier: GPL-3.0-only
"""Block-banded covariance and likelihood against the exact dense model."""
import os
import unittest

import numpy as np

from gw_core.contracts import SampleAxis
from gw_core.periodogram import Observable
from gw_core.spectral_provenance import EmpiricalSampling
from gw_core.stationary_fourier import FourierGeometry
from gw_core.time_varying_fourier import TimeVaryingFourierContract, observe_time_varying_fourier
from lisa_tdi.compiled_response import SECONDARY_CHANNELS
from lisa_tdi.spectral_secondary import (SPLIT_SIDEBAND_CHANNELS, BeatnoteDrift, spectral_covariance_band,
    spectral_secondary_factor_model, spectral_secondary_model, split_carrier_model)
from test_clock_correction import calibration
from test_compiled_response import AET, HAS_NATIVE, RATE, table

BUDGET=dict(max_working_bytes=64_000_000,max_terms=4_000_000_000)
SEGMENTS=6


def observation():
    n=32+(SEGMENTS-1)*16
    g=FourierGeometry(EmpiricalSampling(SampleAxis(.25,n),32,16,SEGMENTS,0,"hann",True),(3,5))
    return TimeVaryingFourierContract(g,AET,Observable.FRACTIONAL_FREQUENCY,("a","e","t"),"local",20,"test")


@unittest.skipUnless(HAS_NATIVE or os.environ.get("LISA_TDI_REQUIRE_NATIVE"),"native backends absent")
class BlockBandTests(unittest.TestCase):
    options=dict(grid_zero_s=0.,generation=2,model_id="band",spectral_measure_id="synthetic",**BUDGET)
    f=(np.arange(300)+.5)*.125/300

    def band(self,measure,bandwidth=2,workers=3,channels=SECONDARY_CHANNELS,**kw):
        return spectral_covariance_band(observation(),table(RATE),self.f,measure,primitive_channels=channels,
            bandwidth=bandwidth,workers=workers,**(self.options|kw))

    def assert_blocks(self,b,dense):
        q=b.rows_per_segment
        for s in range(SEGMENTS):
            for t in range(SEGMENTS):
                exact=dense.covariance[s*q:(s+1)*q,t*q:(t+1)*q]
                np.testing.assert_array_equal(b.block(s,t),exact if abs(s-t)<=b.bandwidth else 0*exact)
        self.assertEqual(b.response_sha256,dense.response_sha256)
        self.assertEqual(b.weight_sha256,dense.weight_sha256)

    def test_blocks_match_every_dense_topology(self):
        w=1.+np.arange(12)*np.ones((300,1))
        dense=spectral_secondary_model(observation(),table(RATE),self.f,w,**self.options)
        for bandwidth in (0,2,SEGMENTS-1):
            self.assert_blocks(self.band(w,bandwidth),dense)
        self.assertEqual(self.band(w,workers=1)._covariance,self.band(w,workers=7)._covariance)
        factor=(np.arange(300*12*2)%7-3.+1j*(np.arange(300*12*2)%5)).reshape(300,12,2)
        self.assert_blocks(self.band(factor),spectral_secondary_factor_model(observation(),table(RATE),
            self.f,factor,primitive_channels=SECONDARY_CHANNELS,**self.options))
        base=calibration()
        cal=type(base)(base.clock_gains,base.optical_ratios,base.modulation_ratios,
                       BeatnoteDrift((1e-7,)*30,0.,True))
        w=np.ones((300,57))
        self.assert_blocks(self.band(w,channels=SPLIT_SIDEBAND_CHANNELS,calibration=cal),
            split_carrier_model(observation(),table(RATE),self.f,w,calibration=cal,
                                primitive_channels=SPLIT_SIDEBAND_CHANNELS,**self.options))

    def test_likelihood(self):
        w=np.ones((300,12))
        o=observation()
        dense=spectral_secondary_model(o,table(RATE),self.f,w,**self.options)
        x=np.random.default_rng(3).standard_normal((o.geometry.used_samples,3))
        data=observe_time_varying_fourier(x,o,**BUDGET)
        exact=dense.nll(data,**BUDGET)
        full=self.band(w,SEGMENTS-1).factor(**BUDGET)
        self.assertAlmostEqual(full.nll(data)/exact,1.,delta=1e-11)
        # A narrower band is an approximation: compare with its own matrix.
        b=self.band(w,2)
        m=np.block([[b.block(i,j) for j in range(SEGMENTS)] for i in range(SEGMENTS)])
        z=data.coefficients
        reference=.5*(len(z)*np.log(2*np.pi)+np.linalg.slogdet(m)[1]+z@np.linalg.solve(m,z))
        self.assertAlmostEqual(b.factor(**BUDGET).nll(data)/reference,1.,delta=1e-10)

    def test_narrowing_and_truncation_diagnostic(self):
        w=np.ones((300,12))
        wide=self.band(w,4)
        narrow=wide.narrow(2)
        self.assertEqual(narrow._covariance,self.band(w,2)._covariance)
        reference,cut=wide.factor(**BUDGET),narrow.factor(**BUDGET)
        # Coloring applies the factor: its columns rebuild the covariance.
        n=observation().dimension
        factor=np.stack([reference.color(e) for e in np.eye(n)],axis=1)
        m=np.block([[wide.block(i,j) for j in range(SEGMENTS)] for i in range(SEGMENTS)])
        d=np.sqrt(np.diag(m))
        np.testing.assert_allclose(factor@factor.T/d/d[:,None],m/d/d[:,None],atol=1e-14,rtol=0)
        # Sampled moments against the exact ones of the two Gaussians.
        inverse=np.linalg.solve(np.stack([cut.color(e) for e in np.eye(n)],axis=1),factor)
        x=np.linalg.eigvalsh(inverse.T@inverse)-1
        mean,std=reference.nll_difference(cut,draws=2000,seed=5)
        exact=np.sqrt(.5*(x*x).sum())
        self.assertAlmostEqual(std/exact,1.,delta=.1)
        self.assertAlmostEqual(mean,.5*(x-np.log1p(x)).sum(),delta=5*exact/np.sqrt(2000))
        self.assertEqual(reference.nll_difference(reference,draws=2,seed=1),(0.,0.))
        for bad in (lambda:wide.narrow(5),lambda:wide.narrow(-1),lambda:reference.color(np.zeros(3)),
                    lambda:reference.nll_difference(wide,draws=2,seed=1),
                    lambda:reference.nll_difference(cut,draws=1,seed=1)):
            with self.assertRaises(ValueError):
                bad()

    def test_invalid_input(self):
        w=np.ones((300,12))
        for bad in (dict(bandwidth=SEGMENTS),dict(bandwidth=-1),dict(bandwidth=True),dict(workers=0),
                    dict(channels=SECONDARY_CHANNELS[::-1])):
            with self.assertRaises(ValueError):
                self.band(w,**bad)
        with self.assertRaises(MemoryError):
            self.band(w,max_working_bytes=100_000)
        b=self.band(w)
        with self.assertRaises(MemoryError):
            b.factor(max_working_bytes=1000,max_terms=10**9)
        with self.assertRaises(ValueError):
            b.factor(max_working_bytes=10**8,max_terms=10)
        with self.assertRaises(ValueError):
            b.block(0,SEGMENTS)
        with self.assertRaises(ValueError):
            b.factor(**BUDGET).nll(np.zeros(3))
        # A noiseless model has no density.
        with self.assertRaises(ValueError):
            self.band(0*w).factor(**BUDGET)


if __name__=="__main__":
    unittest.main()
