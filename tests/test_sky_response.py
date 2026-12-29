import unittest

import numpy as np

from lisa_tdi.channel_basis import xyz_to_aet_matrix
from lisa_tdi.ephemeris import C_M_S
from lisa_tdi.plane_wave import PolarizationFrame, xyz_response
from lisa_tdi.sky_response import SkyQuadrature, gauss_legendre_sky, isotropic_xyz_response
from test_plane_wave import orbit


class SkyResponseTests(unittest.TestCase):
    def setUp(self):
        self.tau=8.
        self.pos=C_M_S*self.tau*np.array([[0,0,0],[1,0,0],[.5,np.sqrt(3)/2,0]])
        self.geometry=orbit(self.pos)
        self.sky=gauss_legendre_sky(12,24)

    def test_weights_and_multipoles(self):
        k,w=self.sky.k,self.sky.weights
        self.assertAlmostEqual(w.sum(),4*np.pi)
        np.testing.assert_allclose(w@k,0,atol=1e-14)
        np.testing.assert_allclose(np.einsum("d,di,dj->ij",w,k,k),4*np.pi/3*np.eye(3),
                                   atol=1e-14)
        self.assertAlmostEqual(w@((3*k[:,2]**2-1)/2),0.)

    def test_independent_direction_loop_and_rotation(self):
        sky=gauss_legendre_sky(4,8)
        f=np.array([.01,.07])
        t=np.array([10.])
        args=dict(geometry=self.geometry,generation=2)
        result=isotropic_xyz_response(t,f,sky=sky,frequency_chunk=1,sky_chunk=7,**args)
        expected=np.zeros_like(result)
        for k,u,v,w in zip(sky.k,sky.u,sky.v,sky.weights):
            for i,freq in enumerate(f):
                y=xyz_response(t,freq,frame=PolarizationFrame(u,v,k),**args)
                expected[:,i]+=w*np.einsum("tip,tjp->tij",y,y.conj())/(8*np.pi)
        np.testing.assert_allclose(result,expected,rtol=1e-12,atol=1e-13)
        angle=np.arange(len(sky.k))[:,None]*.37
        rotated=SkyQuadrature(sky.k,np.cos(angle)*sky.u+np.sin(angle)*sky.v,
                             -np.sin(angle)*sky.u+np.cos(angle)*sky.v,sky.weights)
        np.testing.assert_allclose(isotropic_xyz_response(t,f,sky=rotated,**args),
                                   result,atol=1e-13,rtol=1e-12)

    def test_low_frequency_and_nonzero_t(self):
        x=.002
        f=np.array([0.,x/(2*np.pi*self.tau),.013,.063])
        basis=xyz_to_aet_matrix()
        for generation,expected in ((1,18/5*x**4),(2,288/5*x**6)):
            r=isotropic_xyz_response([0.],f,geometry=self.geometry,sky=self.sky,
                                     generation=generation)[0]
            np.testing.assert_array_equal(r[0],0)
            np.testing.assert_allclose(r,r.conj().swapaxes(-1,-2),atol=1e-12)
            self.assertGreaterEqual(np.linalg.eigvalsh(r).min(),-1e-12)
            aet=basis@r@basis.T
            np.testing.assert_allclose(aet[1].diagonal()[:2],expected,rtol=1e-4)
            self.assertGreater(aet[2,2,2].real,0)
            self.assertGreater(aet[3,2,2].real,0)
            np.testing.assert_allclose(aet[:,0,0],aet[:,1,1],rtol=1e-10,atol=1e-13)
            translation=orbit(self.pos+C_M_S*np.array([17.,-30.,43.]))
            actual=isotropic_xyz_response([0.],f,geometry=translation,sky=self.sky,
                                          generation=generation)[0]
            np.testing.assert_allclose(actual,r,atol=1e-12,rtol=1e-11)
