# SPDX-License-Identifier: GPL-3.0-only
import importlib.util
import os
import unittest

import numpy as np

from gw_core.contracts import SampleAxis
from lisa_tdi.channel_basis import xyz_to_aet_matrix
from lisa_tdi.ephemeris import C_M_S, GeometricDelays, HermiteOrbit
from lisa_tdi.native_broadband import NativeGeometry
from lisa_tdi.plane_wave import PolarizationFrame, xyz_response
from lisa_tdi.sky_response import gauss_legendre_sky, isotropic_xyz_response
from lisa_tdi.stochastic_sky import IsotropicSkyDraws, FrozenSkyTransfer, FrozenSkyProjector, MovingSkyProjector

HAS_NATIVE=importlib.util.find_spec("lisa_tdi_native") is not None


def draws(axis, sky, seed=2701, start=-128.):
    f=np.fft.rfftfreq(axis.sample_count,1/axis.sample_rate_hz)
    psd=np.zeros(len(f))
    valid=(f>=.008)&(f<=.08)
    psd[valid]=1e-40*(f[valid]/.01)**-3
    return IsotropicSkyDraws(axis,start,psd,sky,seed)


def geometry(curved=False):
    times=np.array([-600.,-200.,200.,600.])
    positions=C_M_S*np.array([[3.,2.,4.],[11.,2.,4.],[5.,10.,4.]])
    velocities=C_M_S*np.array([[1e-4,0.,0.],[1.01e-4,2e-6,-1e-6],[.98e-4,1e-6,3e-6]]) if curved else np.zeros((3,3))
    states=[(times,p+times[:,None]*v,np.broadcast_to(v,(len(times),3)))
            for p,v in zip(positions,velocities)]
    return GeometricDelays(tuple(HermiteOrbit(*s) for s in states)),NativeGeometry(states)


class SkyDrawTests(unittest.TestCase):
    def test_seed_and_physical_weights(self):
        plan=draws(SampleAxis(1.,128),gauss_legendre_sky(3,6))
        a=plan.draw_node(4,0)
        np.testing.assert_array_equal(a,plan.draw_node(4,0))
        self.assertFalse(np.array_equal(a,plan.draw_node(4,1)))
        self.assertFalse(np.array_equal(a,plan.draw_node(5,0)))
        self.assertFalse(a[plan.total_strain_psd==0].any())
        self.assertEqual(plan.manifest(4),plan.manifest(4))
        self.assertNotEqual(plan.manifest(4),plan.manifest(5))
        self.assertAlmostEqual(np.sum(plan.sky.weights/(8*np.pi))*2,1.)
        k=np.flatnonzero(plan.total_strain_psd>0)[0]
        # Independent check of the actual normalization and per-node RNG.
        rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence(2701,spawn_key=(4,0))))
        re=rng.standard_normal((len(plan._f),2))
        im=rng.standard_normal((len(plan._f),2))
        scale=np.sqrt(plan.sample_axis.sample_count*plan.sample_axis.sample_rate_hz
                      *plan.total_strain_psd[k]*plan.sky.weights[0]/(32*np.pi))
        np.testing.assert_allclose(a[k],scale*(re[k]+1j*im[k]),rtol=3e-15,atol=0.)
        with self.assertRaises(ValueError):
            plan.draw_node(-1,0)
        with self.assertRaises(ValueError):
            plan.draw_node(0,len(plan.sky.k))
        p=plan.total_strain_psd.copy()
        p[0]=1e-40
        with self.assertRaises(ValueError):
            IsotropicSkyDraws(plan.sample_axis,0.,p,plan.sky,0)


@unittest.skipIf(not HAS_NATIVE,"native LISA extension not installed")
class NativeStochasticSkyTests(unittest.TestCase):
    def test_absolute_phase_frozen_kernel_and_budget(self):
        ref,native=geometry(True)
        sky=gauss_legendre_sky(2,4)
        f=np.array([.007,.019,.053])
        epoch=20.
        with self.assertRaises(ValueError):
            FrozenSkyTransfer(f,geometry=native,epoch_s=epoch,sky=sky,generation=2,max_transfer_bytes=4)
        transfer=FrozenSkyTransfer(f,geometry=native,epoch_s=epoch,sky=sky,generation=2,
                                   workers=4,max_transfer_bytes=100000)
        rng=np.random.default_rng(42)
        coeff=rng.normal(size=(len(f),len(sky.k),2))+1j*rng.normal(size=(len(f),len(sky.k),2))
        a=transfer.project(coeff,workers=1)
        b=transfer.project(coeff,workers=4)
        np.testing.assert_array_equal(a.view(np.uint64),b.view(np.uint64))
        expected=np.zeros_like(a)
        for i,frequency in enumerate(f):
            for d,(u,v,k) in enumerate(zip(sky.u,sky.v,sky.k)):
                frame=PolarizationFrame(u,v,k)
                # Independent harmonic oracle includes the epoch carrier.
                r=xyz_response(np.array([epoch]),frequency,geometry=ref,frame=frame,generation=2)[0]
                expected[i]+=r@coeff[i,d]*np.exp(-2j*np.pi*frequency*epoch)
        np.testing.assert_allclose(a,expected,rtol=2e-10,atol=1e-12)
        with self.assertRaises(ValueError):
            transfer.project(coeff[:-1])
        with self.assertRaises(ValueError):
            transfer.project(coeff*np.nan)

    def test_stationary_moving_and_frozen_same_latent_draw(self):
        _,native=geometry(False)
        plan=draws(SampleAxis(8.,2048),gauss_legendre_sky(2,4))
        obs=SampleAxis(1.,64)
        mover=MovingSkyProjector(plan,geometry=native,observation_axis=obs,
          observation_start_s=0.,generation=2,workers=4,max_geometry_bytes=2000000)
        frozen=FrozenSkyProjector(plan,geometry=native,epoch_s=0.,generation=2,workers=4,
                                  max_transfer_bytes=1000000,max_latent_bytes=1000000)
        expected=frozen.draw_time_series(9)[1024:1024+64*8:8]
        a=mover.draw_xyz(9,workers=1)
        b=mover.draw_xyz(9,workers=4)
        np.testing.assert_array_equal(a.view(np.uint64),b.view(np.uint64))
        error=np.linalg.norm(a-expected,axis=0)/np.linalg.norm(expected,axis=0)
        self.assertLess(float(np.max(error)),1e-5)
        with self.assertRaises(ValueError):
            MovingSkyProjector(plan,geometry=native,observation_axis=obs,observation_start_s=100.,
                               generation=2,max_geometry_bytes=2000000)
        with self.assertRaises(ValueError):
            MovingSkyProjector(plan,geometry=native,observation_axis=obs,observation_start_s=0.,
                               generation=2,max_geometry_bytes=4)

    def test_independent_ensemble_complex_csd(self):
        ref,native=geometry(True)
        sky=gauss_legendre_sky(3,6)
        plan=draws(SampleAxis(.5,128),sky)
        frozen=FrozenSkyProjector(plan,geometry=native,epoch_s=0.,generation=2,workers=4,
                                  max_transfer_bytes=2000000,max_latent_bytes=2000000)
        active=frozen.active
        f=plan._f[active]
        model=isotropic_xyz_response([0.],f,geometry=ref,sky=sky,generation=2)[0]
        basis=xyz_to_aet_matrix()
        model=(basis@model@basis.T)*plan.total_strain_psd[active,None,None]
        total=np.zeros_like(model)
        for realization in range(256):
            coeff=frozen.draw_fourier(realization,workers=1)[active]@basis.T
            total+=coeff[:,:,None]*coeff[:,None,:].conj()
        empirical=total*2/(256*plan.sample_axis.sample_rate_hz*plan.sample_axis.sample_count)
        auto=model.diagonal(axis1=1,axis2=2).real
        scale=np.sqrt(auto[:,:,None]*auto[:,None,:])
        self.assertLess(float(np.max(abs(empirical-model)/scale)),.35)


class NativeAvailability(unittest.TestCase):
    def test_required_native(self):
        if os.environ.get("LISA_TDI_REQUIRE_NATIVE")=="1":
            self.assertTrue(HAS_NATIVE)
