# SPDX-License-Identifier: GPL-3.0-only
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from lisa_tdi.michelson import Measurement, michelson_xyz
from lisa_tdi.intermediary import eta_links
from lisa_tdi.native_retarded import eta_links_native, michelson_xyz_native
from lisa_tdi.retarded import TabulatedDelays

HAS_NATIVE = importlib.util.find_spec("lisa_tdi_native") is not None


class NativeRetardedTests(unittest.TestCase):
    def setUp(self):
        if not HAS_NATIVE:
            if os.environ.get("LISA_TDI_REQUIRE_NATIVE") == "1":
                self.fail("native extension required")
            self.skipTest("native extension not installed")

    def test_curved_nonreciprocal_delays_and_support(self):
        n = 2048
        cadence = .25
        t = np.arange(n)*cadence
        knots = np.linspace(-100., t[-1]+20., 15)
        tau = np.array([8.11,8.21,8.41,8.31,8.51,8.61])
        rate = 1e-4*np.array([1.,2.,-3.,-1.,2.,-2.])
        curve = 2e-8*np.arange(1.,7.)
        table = TabulatedDelays(knots, tau+knots[:,None]*rate+knots[:,None]**2*curve,
                                rate+2*knots[:,None]*curve)
        x = np.cos(2*np.pi*t[:,None]*np.linspace(.016,.09,6)+np.arange(6))
        for generation in (1,2):
            for observable in Measurement:
                for degree in (3,15,31):
                    cfg=dict(start_s=0.,cadence_s=cadence,delays=table,generation=generation,
                             observable=observable,degree=degree)
                    reference=michelson_xyz(x,**cfg)
                    a=michelson_xyz_native(x,**cfg,workers=1)
                    b=michelson_xyz_native(x,**cfg,workers=4)
                    np.testing.assert_array_equal(a.valid,reference.valid)
                    np.testing.assert_array_equal(a.valid,b.valid)
                    np.testing.assert_array_equal(a.xyz.view(np.uint64),b.xyz.view(np.uint64))
                    np.testing.assert_allclose(a.xyz,reference.xyz,atol=5e-14,rtol=0)
                    self.assertTrue(np.all(np.isnan(a.xyz[~a.valid])))

    def test_independent_affine_laser_oracle_and_doppler(self):
        n=4096
        cadence=.25
        t=np.arange(n)*cadence
        tau=np.array([8.1,8.2,8.4,8.3,8.5,8.6])
        rate=1e-4*np.array([1.,2.,-3.,-1.,2.,-2.])
        knots=np.array([-100.,t[-1]+1.])
        table=TabulatedDelays(knots,tau+knots[:,None]*rate,np.tile(rate,(2,1)))
        freq=np.array([.016,.023,.031])
        def laser(i,q):
            return np.sin(2*np.pi*freq[i]*q+.4*i)
        links=((0,1),(1,0),(0,2),(2,0),(1,2),(2,1))
        x=np.column_stack([(1-rate[j])*laser(s,t-tau[j]-rate[j]*t)-laser(r,t)
                           for j,(s,r) in enumerate(links)])
        cfg=dict(start_s=0.,cadence_s=cadence,delays=table,generation=2)
        out=michelson_xyz_native(x,**cfg,observable=Measurement.FRACTIONAL_FREQUENCY,workers=2)
        unweighted=michelson_xyz_native(x,**cfg,observable=Measurement.PHASE,workers=2)
        mask=out.valid[:,0]
        # Independent explicitly written X2 beams, telescoping sender laser.
        values=[]
        for beam in ((3,2,1,0,1,0,3,2),(1,0,3,2,3,2,1,0)):
            a,b=1.,0.
            for j in beam:
                a,b=(1-rate[j])*a,(1-rate[j])*b-tau[j]
            values.append(a*laser(0,a*t[mask]+b))
        oracle=values[0]-values[1]
        np.testing.assert_allclose(out.xyz[mask,0],oracle,rtol=0,atol=2e-12)
        self.assertGreater(np.std(unweighted.xyz[mask,0]),20*np.std(out.xyz[mask,0]))

    def test_blocks_rows_and_memory_map_change_no_bit(self):
        n = 3000
        rng = np.random.default_rng(8)
        x = rng.normal(size=(n,18))
        knots = np.array([-200.,400.,1000.])
        rate = 1e-4*np.array([1.,2.,-3.,-1.,2.,-2.])
        table = TabulatedDelays(knots,8.3+np.arange(6)*.1+knots[:,None]*rate,np.tile(rate,(3,1)))
        cfg = dict(start_s=.1,cadence_s=.25,delays=table)
        parts = x[:,:6],x[:,6:12],x[:,12:]
        reference,valid = eta_links(*parts,**cfg)
        eta,ok = eta_links_native(*parts,**cfg)
        np.testing.assert_array_equal(ok,valid)
        np.testing.assert_allclose(eta,reference,rtol=0,atol=1e-13)
        small = eta_links_native(*parts,**cfg,block_samples=377,workers=3,rows=(900,2500))[0]
        self.assertEqual(small.tobytes(),eta[900:2500].tobytes())
        cfg.update(generation=2,observable=Measurement.FRACTIONAL_FREQUENCY)
        whole = michelson_xyz_native(x[:,:6],**cfg)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"links.f64"
            x[:,:6].tofile(path)
            mapped = np.memmap(path,dtype=float,mode="r",shape=(n,6))
            pieces = [michelson_xyz_native(mapped,**cfg,rows=(a,min(a+701,n)),block_samples=250,workers=2)
                      for a in range(0,n,701)]
            del mapped
        for name in ("xyz","valid","time_s"):
            joined = np.concatenate([getattr(p,name) for p in pieces])
            self.assertEqual(joined.tobytes(),getattr(whole,name).tobytes())
        for bad in (dict(rows=(5,5)),dict(rows=(0,n+1)),dict(block_samples=0)):
            with self.assertRaises(ValueError):
                michelson_xyz_native(x[:,:6],**cfg,**bad)
        x[1500,0] = np.nan
        with self.assertRaises(ValueError):
            michelson_xyz_native(x[:,:6],**cfg)

    def test_ephemeris_support_and_no_wrap(self):
        x=np.ones((128,6))
        table=TabulatedDelays(np.array([0.,127.]),np.full((2,6),8.),np.zeros((2,6)))
        cfg=dict(start_s=0.,cadence_s=1.,delays=table,generation=2,observable=Measurement.PHASE)
        with self.assertRaises(ValueError):
            michelson_xyz_native(x,**cfg)
        with self.assertRaises(ValueError):
            michelson_xyz_native(x,**cfg,workers=0)
