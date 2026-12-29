import os
import unittest

import numpy as np

from lisa_tdi.ephemeris import C_M_S
from lisa_tdi.native_sky import isotropic_xyz_response_native
from lisa_tdi.sky_response import gauss_legendre_sky, isotropic_xyz_response
from test_plane_wave import orbit


@unittest.skipUnless(os.environ.get("LISA_TDI_REQUIRE_NATIVE")=="1","native extension CI job")
class NativeSkyTests(unittest.TestCase):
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
