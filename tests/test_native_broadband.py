# SPDX-License-Identifier: GPL-3.0-only
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from lisa_tdi.broadband import SampledStrain, link_strain_response, xyz_strain_response
from lisa_tdi.ephemeris import C_M_S, GeometricDelays, HermiteOrbit
from lisa_tdi import native_broadband
from lisa_tdi.native_broadband import (NativeGeometry, NativeStrain,
    link_strain_response_native, link_velocity_correction_native,
    xyz_strain_response_native, xyz_velocity_correction_native)
from lisa_tdi.optical_links import LINKS
from lisa_tdi.plane_wave import PolarizationFrame, xyz_response

HAS_NATIVE=importlib.util.find_spec("lisa_tdi_native") is not None


def geometries(curved=True):
    times=np.array([-1000.,-501.,-20.,123.,657.,1000.])
    positions=C_M_S*np.array([[3.,2.,4.],[11.,2.,4.],[5.,10.,4.]])
    velocities=C_M_S*np.array([[1e-4,0.,0.],[1.01e-4,2e-6,-1e-6],[.98e-4,1e-6,3e-6]]) if curved else np.zeros((3,3))
    acceleration=C_M_S*np.array([[1e-10,0.,0.],[0.,-2e-10,1e-10],[2e-10,1e-10,0.]]) if curved else np.zeros((3,3))
    states=[(times,p+times[:,None]*v+.5*times[:,None]**2*a,v+times[:,None]*a)
            for p,v,a in zip(positions,velocities,acceleration)]
    return GeometricDelays(tuple(HermiteOrbit(*s) for s in states)),NativeGeometry(states)


class NativeBroadbandTests(unittest.TestCase):
    def setUp(self):
        if not HAS_NATIVE:
            if os.environ.get("LISA_TDI_REQUIRE_NATIVE")=="1":
                self.fail("native extension required")
            self.skipTest("native extension not installed")

    def test_curved_geometry_and_retarded_rate(self):
        ref,native=geometries()
        q=np.linspace(-300.,300.,79)
        for spacecraft in (1,2,3):
            p,v=native.state(spacecraft,q)
            rp,rv=ref.spacecraft[spacecraft-1].state(q)
            np.testing.assert_allclose(p,rp,rtol=0,atol=2e-6)
            np.testing.assert_allclose(v,rv,rtol=0,atol=2e-8)
        for link in LINKS:
            tau,rate=native.at(link,q)
            rtau,rrate=ref.at(link,q)
            np.testing.assert_allclose(tau,rtau,rtol=0,atol=2e-12)
            np.testing.assert_allclose(rate,rrate,rtol=0,atol=2e-14)
            # Cone residual from independent reference orbit states.
            s,r=(int(x)-1 for x in link)
            separation=ref.spacecraft[r].state(q)[0]-ref.spacecraft[s].state(q-tau)[0]
            np.testing.assert_allclose(tau,np.linalg.norm(separation,axis=-1)/C_M_S,
                                       rtol=0,atol=2e-12)
        with self.assertRaises(ValueError):
            native.at("12",[-1000.])

    def test_native_secant_estimated_derivative_and_invalid_support(self):
        q=np.array([-.02,0.,.9,1.3,2.4,3.,3.1,-3.])
        dt=np.array([.03,1e-13,.2,1.2,3.8,0.,.1,.1])
        t=np.arange(-3.,4.)
        values=np.column_stack((t**3-2*t,2*t*t+3))
        m=np.column_stack((3*t*t-2,4*t))
        for deriv in (m,None):
            native=NativeStrain(values,start_s=-3,cadence_s=1,derivatives=deriv)
            ref=SampledStrain(values,start_s=-3,cadence_s=1,derivatives=deriv)
            y,v=native.mean_derivative(q,dt)
            expected,support=ref.mean_derivative(q,dt)
            np.testing.assert_array_equal(v,support)
            np.testing.assert_allclose(y,expected,rtol=0,atol=2e-14)
            self.assertTrue(np.isnan(y[~v]).all())
        y,v=NativeStrain(values,start_s=-3,cadence_s=1,derivatives=m).mean_derivative(q,dt)
        analytic=np.column_stack((3*q*q-3*q*dt+dt*dt-2,4*q-2*dt))
        np.testing.assert_allclose(y[v],analytic[v],atol=2e-14,rtol=0)

    def test_links_and_xyz_harmonic_oracle_worker_parity(self):
        ref,geometry=geometries()
        frame=PolarizationFrame([1,0,0],[0,1,0],[0,0,1])
        t=np.arange(100.,180.,.7)
        q=np.arange(-100.,200.25,.25)
        f=np.linspace(.005,.08,17)
        rng=np.random.default_rng(42)
        a=rng.normal(size=(len(f),2))+1j*rng.normal(size=(len(f),2))
        phase=np.exp(2j*np.pi*q[:,None]*f)
        h=(phase@a).real
        dh=(phase@(2j*np.pi*f[:,None]*a)).real
        s=NativeStrain(h,start_s=q[0],cadence_s=.25,derivatives=dh)
        oracle=SampledStrain(h,start_s=q[0],cadence_s=.25,derivatives=dh)
        links=link_strain_response_native(t,geometry=geometry,frame=frame,strain=s,workers=4)
        lref=link_strain_response(t,geometry=ref,frame=frame,strain=oracle)
        np.testing.assert_array_equal(links.valid,lref.valid)
        np.testing.assert_allclose(links.values,lref.values,atol=3e-12,rtol=0)
        for generation in (1,2):
            settings=dict(geometry=geometry,frame=frame,strain=s,generation=generation)
            a1=xyz_strain_response_native(t,**settings,workers=1)
            a4=xyz_strain_response_native(t,**settings,workers=4)
            expected=xyz_strain_response(t,geometry=ref,frame=frame,strain=oracle,generation=generation)
            np.testing.assert_array_equal(a1.valid,expected.valid)
            np.testing.assert_array_equal(a1.valid,a4.valid)
            np.testing.assert_array_equal(a1.values.view(np.uint64),a4.values.view(np.uint64))
            np.testing.assert_allclose(a1.values,expected.values,atol=3e-11,rtol=0)
            analytic=sum((xyz_response(t,x,geometry=ref,frame=frame,generation=generation)@v).real
                         for x,v in zip(f,a))
            self.assertLess(np.linalg.norm(a1.values-analytic)/np.linalg.norm(analytic),1e-5)
        short=NativeStrain(np.ones((10,2)),start_s=100,cadence_s=1)
        result=xyz_strain_response_native(t,geometry=geometry,frame=frame,strain=short,generation=2)
        self.assertFalse(result.valid.any())
        self.assertTrue(np.isnan(result.values).all())

    def test_collinear_link_and_invalid_workers(self):
        _,g=geometries(False)
        s=NativeStrain(np.ones((401,2)),start_s=-100,cadence_s=1)
        frame=PolarizationFrame([0,1,0],[0,0,1],[1,0,0])
        y=link_strain_response_native([100,110],geometry=g,frame=frame,strain=s)
        np.testing.assert_array_equal(y.values,0.)
        with self.assertRaises(ValueError):
            link_strain_response_native([100],geometry=g,frame=frame,strain=s,workers=0)

    def test_blocks_splits_and_memory_map_change_no_bit(self):
        _,geometry=geometries()
        frame=PolarizationFrame([1,0,0],[0,1,0],[0,0,1])
        rng=np.random.default_rng(66)
        h,dh=rng.normal(size=(2,2400,2))
        # The record starts and stops inside the times: both edges are tested.
        config=dict(start_s=-20.,cadence_s=.1)
        t=np.arange(0.,300.,.37)
        kw=dict(geometry=geometry,frame=frame)
        calls=[link_strain_response_native,link_velocity_correction_native,
               lambda *a,**k:xyz_strain_response_native(*a,generation=2,**k),
               lambda *a,**k:xyz_velocity_correction_native(*a,generation=1,**k)]
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"strain.f64"
            h.tofile(path)
            mapped=np.memmap(path,dtype=float,mode="r",shape=h.shape)
            for derivatives in (None,dh):
                strain=NativeStrain(h,derivatives=derivatives,**config)
                for call in calls:
                    whole=call(t,strain=strain,**kw)
                    self.assertTrue(whole.valid.any() and not whole.valid.all())
                    parts=np.concatenate([call(x,strain=strain,workers=2,**kw).values for x in (t[:101],t[101:])])
                    self.assertEqual(whole.values.tobytes(),parts.tobytes())
                    with mock.patch.object(native_broadband,"BLOCK_TIMES",97), \
                            mock.patch.object(native_broadband,"BLOCK_SAMPLES",1500):
                        small=call(t,strain=NativeStrain(mapped,derivatives=derivatives,**config),**kw)
                    self.assertEqual(whole.values.tobytes(),small.values.tobytes())
                    shuffled=rng.permutation(len(t))
                    np.testing.assert_array_equal(call(t[shuffled],strain=strain,**kw).values,whole.values[shuffled])
            del mapped

    def test_short_first_window_is_widened(self):
        _,geometry=geometries()
        frame=PolarizationFrame([1,0,0],[0,1,0],[0,0,1])
        strain=NativeStrain(np.random.default_rng(1).normal(size=(4000,2)),start_s=-100,cadence_s=.1)
        config=dict(geometry=geometry,frame=frame,strain=strain,generation=2)
        t=np.arange(0.,200.,3.)
        expected=xyz_strain_response_native(t,**config).values
        window,seen=native_broadband._window,[]

        def short(strain,geometry,frame,times,links,margin_s):
            seen.append(margin_s)
            return window(strain,geometry,frame,times,links,margin_s-60)
        with mock.patch.object(native_broadband,"_window",short):
            actual=xyz_strain_response_native(t,**config).values
        self.assertGreater(len(seen),1)
        self.assertEqual(expected.tobytes(),actual.tobytes())
