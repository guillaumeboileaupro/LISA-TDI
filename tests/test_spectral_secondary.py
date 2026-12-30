# SPDX-License-Identifier: GPL-3.0-only
"""Independent spectral-mode and joint-likelihood qualification."""
import unittest
import os
from dataclasses import replace
import time
import numpy as np

from gw_core.time_varying_fourier import observe_time_varying_fourier
from gw_core.contracts import SampleAxis
from gw_core.spectral_provenance import EmpiricalSampling
from gw_core.stationary_fourier import FourierGeometry
from lisa_tdi.spectral_secondary import (spectral_secondary_model,spectral_secondary_covariance_block,
    spectral_secondary_factor_model,spectral_secondary_factor_block)
from lisa_tdi.compiled_response import SECONDARY_CHANNELS
from lisa_tdi.retarded import TabulatedDelays
from test_compiled_response import HAS_NATIVE,XYZ,AET,BASIS,TAU,RATE,observation,table,fourier_operator
from test_secondary_response import BEAMS,REVERSE

BUDGET = dict(max_working_bytes=16_000_000,max_terms=50_000_000)


def oracle_modes(o, f, weights, generation, rate):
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
    return np.einsum("it,fta->fia",a,h.reshape(len(f),-1,12))*np.sqrt(weights[:,None,:])


def oracle(o,f,weights,generation,rate):
    b=oracle_modes(o,f,weights,generation,rate)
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

    def test_exact_rectangular_tiles_and_identity(self):
        o=observation(AET);f=np.linspace(.001,.125,31)
        w=np.random.default_rng(42).uniform(.1,2.,(len(f),12))*1e-40
        def tile(left,right,weights=w):
            return spectral_secondary_covariance_block(o,table(RATE),f,weights,left=left,right=right,
                grid_zero_s=0.,generation=2,model_id="affine fixture",
                spectral_measure_id="independent primitive measure",**BUDGET)
        dense=model(o,f,w)
        ranges=((0,1),(1,2))
        assembled=np.zeros_like(dense.covariance)
        for l in ranges:
            for r in ranges:
                b=tile(l,r)
                self.assertTrue(b.matches(dense))
                self.assertFalse(b.covariance.flags.writeable)
                assembled[b.row_slice,b.column_slice]=b.covariance
                np.testing.assert_array_equal(b.covariance,tile(r,l).covariance.T)
        np.testing.assert_array_equal(assembled,dense.covariance)
        b=tile((0,2),(1,2)) # overlapping rectangles, not disjoint-only
        np.testing.assert_array_equal(b.covariance,dense.covariance[b.row_slice,b.column_slice])
        self.assertFalse(b.matches(tile((0,2),(1,2),weights=2*w)))
        for invalid in ((0,0),(-1,1),(2,2),(True,1)):
            with self.assertRaises(ValueError):tile(invalid,(0,1))
        print("rectangular block reconstruction: all entries bit-identical")

    def test_distant_tiles_under_discriminating_memory_budget(self):
        base=observation(AET)
        def local(count,first):
            n=8+(count-1)*4
            g=FourierGeometry(EmpiricalSampling(SampleAxis(.25,n),8,4,count,0,"hann",True),(1,3))
            return replace(base,geometry=g,first_sample_index=base.first_sample_index+4*first)
        o=local(1000,0)
        rate=RATE*1e-4
        knots=np.array([-200.,20000.])
        delay=TabulatedDelays(knots,TAU+knots[:,None]*rate,np.tile(rate,(2,1)))
        f=np.linspace(.001,.12,7);w=np.ones((len(f),12))*1e-40
        opts=dict(grid_zero_s=0.,generation=2,model_id="distant affine",
            spectral_measure_id="independent primitive measure",max_working_bytes=200_000,max_terms=20_000_000)
        with self.assertRaises(MemoryError):
            spectral_secondary_model(o,delay,f,w,**opts)
        started=time.perf_counter()
        block=spectral_secondary_covariance_block(o,delay,f,w,left=(0,2),right=(997,3),**opts)
        seconds=time.perf_counter()-started
        self.assertEqual(block.covariance.shape,(24,36))
        # Independent direct affine phases for two short windows separated by
        # 15952 seconds; no full 12000-coordinate matrix in the oracle.
        l=oracle_modes(local(2,0),f,w,2,rate)
        r=oracle_modes(local(3,997),f,w,2,rate)
        expected=np.einsum("fia,fja->ij",l,r.conj()).real
        sd_l=np.sqrt(np.einsum("fia,fia->i",l,l.conj()).real)
        sd_r=np.sqrt(np.einsum("fia,fia->i",r,r.conj()).real)
        err=np.max(abs(block.covariance-expected)/sd_l[:,None]/sd_r[None,:])
        self.assertLess(err,1e-10)
        self.assertGreater(np.max(abs(expected)/sd_l[:,None]/sd_r[None,:]),.01)
        print(f"distant block: full dimension={o.dimension}, tile={block.covariance.shape}, "
              f"output_bytes={block.covariance.nbytes}, budget=200000, time_s={seconds:.6g}, scaled_error={err:.3e}")

    def test_complex_primitive_factors_against_independent_csd(self):
        f=np.linspace(.001,.125,31)
        rng=np.random.default_rng(128)
        # Diagonal residual powers plus a nontrivial complex shared mode.
        # Driver-level cross spectra preserve OMS and TM auto powers.
        powers=rng.uniform(.1,2.,(len(f),12))*1e-40
        share=np.linspace(.05,.65,12)
        phase=np.exp(1j*2*np.pi*f[:,None]*np.linspace(-8.,8.,12))
        factor=np.zeros((len(f),12,13),complex)
        a=np.arange(12)
        factor[:,a,a]=np.sqrt(powers*(1-share))
        factor[:,:,12]=np.sqrt(powers*share)*phase
        csd=factor@factor.conj().transpose(0,2,1)
        np.testing.assert_allclose(csd[:,a,a],powers,rtol=2e-15,atol=0.)
        self.assertGreater(np.max(abs(csd.imag)),1e-42)
        for gen in (1,2):
            for channels in (XYZ,AET):
                o=observation(channels)
                options=dict(primitive_channels=SECONDARY_CHANNELS,grid_zero_s=0.,
                    generation=gen,model_id="correlated affine fixture",
                    spectral_measure_id="controlled OMS/TM complex factor",**BUDGET)
                got=spectral_secondary_factor_model(o,table(RATE),f,factor,**options)
                # Independent affine paths, windowing and full CSD contraction,
                # not the native H B complex mixing or a projected Gaussian draw.
                h=oracle_modes(o,f,np.ones_like(powers),gen,RATE)
                ref=np.einsum("fia,fab,fjb->ij",h,csd,h.conj()).real
                sd=np.sqrt(np.diag(ref));err=np.max(abs(got.covariance-ref)/sd[:,None]/sd[None,:])
                self.assertLess(err,3e-12)
                wrong=np.einsum("fia,fab,fjb->ij",h,csd.conj(),h.conj()).real
                self.assertGreater(np.max(abs(wrong-ref)/sd[:,None]/sd[None,:]),.01)
                b=spectral_secondary_factor_block(o,table(RATE),f,factor,left=(0,1),right=(1,2),**options)
                self.assertTrue(b.matches(got))
                np.testing.assert_array_equal(b.covariance,got.covariance[b.row_slice,b.column_slice])
                bt=spectral_secondary_factor_block(o,table(RATE),f,factor,left=(1,2),right=(0,1),**options)
                np.testing.assert_array_equal(bt.covariance,b.covariance.T)
                self.assertFalse(b.matches(spectral_secondary_factor_model(
                    o,table(RATE),f,factor.conj(),**options)))
                print(f"correlated TDI-{gen} {channels}: scaled full-CSD error={err:.3e}")
        # Invariant under independent phase rotations of columns. Input
        # provenance is intentionally distinct even when the CSD agrees.
        rotated=factor*np.exp(1j*np.linspace(-1.,1.,13))[None,None,:]
        other=spectral_secondary_factor_model(o,table(RATE),f,rotated,**options)
        self.assertFalse(b.matches(other))
        np.testing.assert_allclose(other.covariance/sd[:,None]/sd[None,:],
                                   got.covariance/sd[:,None]/sd[None,:],rtol=3e-13,atol=3e-13)
        x=rng.standard_normal((16,3))*1e-20
        obs=observe_time_varying_fourier(x,o,**BUDGET)
        norm=ref/sd[:,None]/sd[None,:];z=obs.coefficients/sd
        expected=.5*(len(z)*np.log(2*np.pi)+2*np.log(sd).sum()+np.linalg.slogdet(norm)[1]+z@np.linalg.solve(norm,z))
        nll_error=abs(got.nll(obs,**BUDGET)-expected)
        self.assertLess(nll_error,1e-8)
        print(f"correlated affine joint NLL error={nll_error:.3e}")

    def test_factor_diagonal_rank_and_invalid_measure(self):
        o=observation(AET);f=np.linspace(.001,.12,7)
        w=np.ones((len(f),12))*1e-40
        diagonal=np.zeros((len(f),12,12),complex);a=np.arange(12)
        diagonal[:,a,a]=np.sqrt(w)
        options=dict(primitive_channels=SECONDARY_CHANNELS,grid_zero_s=0.,generation=2,
            model_id="factor limits",spectral_measure_id="controlled factor",**BUDGET)
        def run(factors,**kw):
            return spectral_secondary_factor_model(o,table(RATE),f,factors,**(options|kw))
        got=run(diagonal)
        np.testing.assert_array_equal(got.covariance,model(o,f,w).covariance)
        # A highly singular CSD factor is admissible without diagonal jitter.
        rank1=diagonal[:,:,:1]+1j*diagonal[:,:,1:2]
        singular=run(rank1)
        h=oracle_modes(o,f,np.ones_like(w),2,RATE)
        csd=rank1@rank1.conj().transpose(0,2,1)
        ref=np.einsum("fia,fab,fjb->ij",h,csd,h.conj()).real
        scale=np.max(np.diag(ref))
        np.testing.assert_allclose(singular.covariance/scale,ref/scale,atol=2e-12,rtol=2e-12)
        zero=run(np.zeros_like(rank1))
        self.assertTrue(np.all(zero.covariance==0.))
        with self.assertRaises(ValueError):
            zero.nll(observe_time_varying_fourier(np.zeros((16,3)),o,**BUDGET),**BUDGET)
        infinite=diagonal.copy();infinite[0,0,0]=complex(1.,np.inf)
        for bad in (diagonal[:,:,0],diagonal[:,:11],diagonal[:,:,:0],
                    diagonal[::-1]*np.nan,infinite):
            with self.assertRaises(ValueError):run(bad)
        with self.assertRaises(ValueError):run(diagonal,primitive_channels=SECONDARY_CHANNELS[::-1])
        with self.assertRaises(MemoryError):run(diagonal,max_working_bytes=64)
        with self.assertRaises(ValueError):run(diagonal,max_terms=1)
        # Binding must also reject truncated packed factors independently
        # of the Python public shape guard.
        from lisa_tdi_native import secondary_factor_covariance
        d=table(RATE);g=o.geometry;s=g.sampling
        args=(d.times_s.tolist(),d.light_times_s.tolist(),d.light_time_rates.tolist(),
            o.first_sample_index*4.,4.,2,True,s.segment_samples,s.overlap_samples,s.segment_count,
            s.window,s.detrend_mean,list(g.bins),f.tolist(),12)
        with self.assertRaises(ValueError):
            secondary_factor_covariance(*args,diagonal.tobytes()[:-1],[],16_000_000,50_000_000)
        with self.assertRaises(MemoryError):
            secondary_factor_covariance(*args,diagonal.tobytes(),[],64,50_000_000)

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
