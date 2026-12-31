import os
import unittest

import numpy as np

from lisa_tdi.ephemeris import C_M_S
from lisa_tdi.native_sky import isotropic_xyz_response_native, sky_map_response_native
from lisa_tdi.sky_map import HealpixMap, sky_map_response
from lisa_tdi.sky_response import gauss_legendre_sky, isotropic_xyz_response
from test_plane_wave import orbit


@unittest.skipUnless(os.environ.get("LISA_TDI_REQUIRE_NATIVE")=="1","native extension CI job")
class NativeSkyTests(unittest.TestCase):
    def test_sky_maps_against_reference(self):
        positions=C_M_S*np.array([[3.,2.,4.],[11.,2.,4.],[5.,10.,4.]])
        velocities=C_M_S*np.array([[1e-4,0,0],[1.01e-4,2e-6,-1e-6],[.98e-4,1e-6,3e-6]])
        rng=np.random.default_rng(8)
        # Signed intensity and all Stokes parameters.
        stokes=rng.normal(size=(3,4,192))
        maps=[HealpixMap(s[0],"NESTED","galactic",*s[1:]) for s in stokes]
        maps.append(HealpixMap(stokes[0,0],"NESTED","galactic"))
        times,f=[0.,145.],[0.,.0001,.01,.06,.1]
        for generation in (1,2):
            kw=dict(geometry=orbit(positions,velocities),generation=generation)
            a=sky_map_response_native(times,f,maps,workers=1,**kw)
            np.testing.assert_array_equal(a,sky_map_response_native(times,f,maps,workers=3,**kw))
            np.testing.assert_array_equal(a[:,:,0],0)
            for got,m in zip(a,maps):
                ref=sky_map_response(times,f,m,**kw)
                scale=np.max(np.abs(ref),axis=(-2,-1))
                scale[scale==0]=1.
                np.testing.assert_allclose((got-ref)/scale[...,None,None],0,atol=2e-9)
        other=HealpixMap(stokes[0,0],"RING","galactic")
        for bad in ([],[maps[0],other],[None]):
            with self.assertRaises(ValueError):sky_map_response_native(times,f,bad,**kw)
        with self.assertRaises(ValueError):sky_map_response_native(times,f,maps,workers=0,**kw)

    def test_reference_parity_and_worker_determinism(self):
        positions=C_M_S*np.array([[3.,2.,4.],[11.,2.,4.],[5.,10.,4.]])
        velocities=C_M_S*np.array([[1e-4,0,0],[1.01e-4,2e-6,-1e-6],[.98e-4,1e-6,3e-6]])
        geometry=orbit(positions,velocities)
        sky=gauss_legendre_sky(12,24)
        times=np.array([0.,145.])
        f=np.array([0.,.0001,.001,.010,.030,.060,.10])
        for generation in (1,2):
            kw=dict(geometry=geometry,sky=sky,generation=generation)
            ref=isotropic_xyz_response(times,f,**kw)
            a=isotropic_xyz_response_native(times,f,workers=1,**kw)
            b=isotropic_xyz_response_native(times,f,workers=3,**kw)
            np.testing.assert_array_equal(a,b)
            scale=np.max(np.abs(ref),axis=(-2,-1))
            scale[scale==0]=1.
            np.testing.assert_allclose((a-ref)/scale[...,None,None],0,atol=2e-10)
            np.testing.assert_array_equal(a[:,0],0)
