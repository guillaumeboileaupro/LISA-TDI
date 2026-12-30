# SPDX-License-Identifier: GPL-3.0-only
"""Independent spectral-mode and joint-likelihood qualification."""
import unittest
import os
from dataclasses import replace
import numpy as np

from gw_core.time_varying_fourier import observe_time_varying_fourier
from lisa_tdi.spectral_secondary import spectral_secondary_model
from test_compiled_response import HAS_NATIVE,XYZ,AET,BASIS,TAU,RATE,observation,table,fourier_operator
from test_secondary_response import BEAMS,REVERSE

BUDGET = dict(max_working_bytes=16_000_000,max_terms=50_000_000)


def oracle(o, f, weights, generation, rate):
    """Explicit independent affine emission times and complex quadratures."""
    t = o.first_sample_index*4.+np.arange(o.geometry.used_samples)*4.
    h = np.zeros((len(f),len(t),3,12),dtype=complex)
    for row,(p,n) in enumerate(BEAMS):
        for sign,beam in ((1.,p+n if generation==2 else p),(-1.,n+p if generation==2 else n)):
            q,jac=t.copy(),np.ones(len(t))
            for link in beam:
                nxt=(1.-rate[link])*q-TAU[link]
                next_jac=jac*(1.-rate[link])
                for a,epoch,w in ((link,q,jac),(6+link,q,jac),(6+REVERSE[link],nxt,next_jac)):
                    h[:,:,row,a]+=sign*w*np.exp(2j*np.pi*f[:,None]*epoch)
                q,jac=nxt,next_jac
    if o.channels==AET:
        h=np.einsum("ab,ftbc->ftac",BASIS,h)
    a=fourier_operator(o)
    b=np.einsum("it,fta->fia",a,h.reshape(len(f),-1,12))*np.sqrt(weights[:,None,:])
    return np.einsum("fia,fja->ij",b,b.conj()).real


def model(o,f,w,generation=2,rate=RATE,**kw):
    caps=BUDGET|kw
    return spectral_secondary_model(o,table(rate),f,w,grid_zero_s=0.,generation=generation,
        model_id="affine fixture",spectral_measure_id="independent primitive measure",**caps)


class DirectSpectralTests(unittest.TestCase):
    def setUp(self):
        if not HAS_NATIVE:
            if os.environ.get("LISA_TDI_REQUIRE_NATIVE")=="1":
                self.fail("both pinned native kernels required")
            self.skipTest("native kernels not installed")

    def test_broadband_both_generations_and_bases(self):
        f=np.linspace(.001,.125,31)
        w=np.random.default_rng(42).uniform(.1,2.,(len(f),12))*1e-40
        for gen in (1,2):
            for channels in (XYZ,AET):
                o=observation(channels)
                actual=model(o,f,w,generation=gen)
                ref=oracle(o,f,w,gen,RATE)
                sd=np.sqrt(np.diag(ref));err=np.max(abs(actual.covariance-ref)/sd[:,None]/sd[None,:])
                self.assertLess(err,2e-12)
                self.assertFalse(actual.covariance.flags.writeable)
                self.assertTrue(np.array_equal(actual.covariance,actual.covariance.T))
                print(f"direct TDI-{gen} {channels}: scaled full-band error={err:.3e}")
        o=observation(AET);m=model(o,f,w)
        x=np.random.default_rng(23).standard_normal((16,3))*1e-20
        obs=observe_time_varying_fourier(x,o,**BUDGET)
        ref=oracle(o,f,w,2,RATE)
        sd=np.sqrt(np.diag(ref));norm=ref/sd[:,None]/sd[None,:];z=obs.coefficients/sd
        expected=.5*(len(z)*np.log(2*np.pi)+2*np.log(sd).sum()+np.linalg.slogdet(norm)[1]+z@np.linalg.solve(norm,z))
        self.assertAlmostEqual(m.nll(obs,**BUDGET),expected,delta=1e-8)
        bad=observe_time_varying_fourier(x,replace(o,first_sample_index=21),**BUDGET)
        with self.assertRaises(ValueError):m.nll(bad,**BUDGET)

    def test_independent_components_and_invalid_measure(self):
        o=observation(AET);f=np.linspace(.001,.125,20);w=np.ones((len(f),12))*1e-40
        oms=w.copy();oms[:,6:]=0.
        tm=w.copy();tm[:,:6]=0.
        c=model(o,f,w).covariance
        np.testing.assert_allclose((model(o,f,oms).covariance+model(o,f,tm).covariance)/1e-40,
                                   c/1e-40,rtol=3e-13,atol=1e-12)
        for bad in (f[::-1], f+.01, f*0):
            with self.assertRaises(ValueError):model(o,bad,w)
        with self.assertRaises(ValueError):model(o,f,-w)
        with self.assertRaises(MemoryError):model(o,f,w,max_working_bytes=64)
        with self.assertRaises(ValueError):model(o,f,w,max_terms=1)
        singular=model(o,f,np.zeros_like(w))
        obs=observe_time_varying_fourier(np.zeros((16,3)),o,**BUDGET)
        with self.assertRaises(ValueError):singular.nll(obs,**BUDGET)


if __name__=="__main__":
    unittest.main()
