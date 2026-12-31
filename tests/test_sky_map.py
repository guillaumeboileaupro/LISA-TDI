# SPDX-License-Identifier: GPL-3.0-only
"""HEALPix grids and directional maps against analytic and separate references."""
import unittest

import numpy as np

from lisa_tdi.ephemeris import C_M_S
from lisa_tdi.plane_wave import PolarizationFrame, xyz_response
from lisa_tdi.sky_map import (FRAMES, HealpixMap, directional_response, healpix_directions, nested_to_ring,
    polarization_bases, sky_map_response)
from lisa_tdi.sky_response import gauss_legendre_sky, isotropic_xyz_response
from test_plane_wave import orbit

TAU = 8.
POSITIONS = C_M_S*TAU*np.array([[0,0,0],[1,0,0],[.5,np.sqrt(3)/2,0]])
# Tilt the triangle so that no map symmetry axis is its normal.
TILT = np.linalg.qr(np.array([[.3,.8,-.2],[-.5,.4,.9],[.7,.1,.6]]))[0]
# Real polynomials proportional to spherical harmonics, l = 0 to 5.
HARMONICS = {
    (0,0):lambda x,y,z:np.ones_like(z),
    (1,0):lambda x,y,z:z,
    (1,1):lambda x,y,z:x,
    (2,0):lambda x,y,z:(3*z**2-1)/2,
    (2,-1):lambda x,y,z:y*z,
    (2,2):lambda x,y,z:x**2-y**2,
    (3,1):lambda x,y,z:x*(5*z**2-1),
    (4,0):lambda x,y,z:(35*z**4-30*z**2+3)/8,
    (4,3):lambda x,y,z:x*(x**2-3*y**2)*z,
    (5,2):lambda x,y,z:(x**2-y**2)*z*(3*z**2-1),
}


def sky(name,nside,ordering="RING",frame="equatorial"):
    n = healpix_directions(nside,ordering)
    return HealpixMap(HARMONICS[name](*n.T)/(4*np.pi),ordering,frame)


class SkyMapTests(unittest.TestCase):
    def setUp(self):
        self.positions = POSITIONS@TILT.T
        self.options = dict(geometry=orbit(self.positions),generation=2)

    def test_grid_against_healpy(self):
        """Pixel centres printed by healpy at nside 4, seven digits kept."""
        ring = {0:(.1435838,.1435838,.9791667),23:(.5630973,-.1508815,.8125),24:(.7310342,.1454117,.6666667),
            40:(.8660254,0.,.5),100:(.1950903,-.9807853,0.),167:(.7310342,-.1454117,-.6666667),
            168:(.5630973,.1508815,-.8125),191:(.1435838,-.1435838,-.9791667)}
        nested = {0:(.6972167,.6972167,.1666667),7:(.1508815,.5630973,.8125),37:(-.1454117,-.7310342,.6666667),
            64:(.8660254,0.,-.5),100:(-.9109575,-.3773310,-.1666667),133:(.1454117,.7310342,-.6666667),
            170:(-.7310342,-.1454117,-.6666667),191:(.6972167,-.6972167,-.1666667)}
        for ordering,expected in (("RING",ring),("NESTED",nested)):
            n = healpix_directions(4,ordering)
            for p,v in expected.items():
                np.testing.assert_allclose(n[p],v,atol=6e-8)
        for nside in (1,2,8,32):
            index = nested_to_ring(nside)
            np.testing.assert_array_equal(np.sort(index),np.arange(12*nside**2))
            n = healpix_directions(nside,"RING")
            np.testing.assert_allclose(np.sum(n*n,axis=1),1.,atol=1e-14)
            np.testing.assert_allclose(n.mean(0),0.,atol=1e-14)
            np.testing.assert_array_equal(healpix_directions(nside,"NESTED"),n[index])

    def test_ordering_and_frame(self):
        f = [.004,.03]
        reference = sky_map_response([0.],f,sky((4,3),8),**self.options)
        same = sky_map_response([0.],f,sky((4,3),8,"NESTED"),chunk=100,**self.options)
        np.testing.assert_allclose(same,reference,rtol=0,atol=1e-12*abs(reference).max())
        for frame,axes in FRAMES.items():
            np.testing.assert_allclose(axes@axes.T,np.eye(3),atol=1e-15)
            # Turning the detector with the map axes must change nothing.
            turned = dict(self.options,geometry=orbit(self.positions@axes.T))
            got = sky_map_response([0.],f,sky((4,3),8,frame=frame),**turned)
            np.testing.assert_allclose(got,reference,rtol=0,atol=1e-9*abs(reference).max())
        wrong = sky_map_response([0.],f,sky((4,3),8,frame="ecliptic"),**self.options)
        self.assertGreater(abs(wrong-reference).max(),.1*abs(reference).max())

    def test_low_frequency_multipoles_against_closed_form(self):
        """At low frequency sum_p (e_p:D)(e_p:D') = 2D:D' - 4kDD'k + kDk kD'k."""
        arm = lambda a,b:np.outer(*(2*[(self.positions[b]-self.positions[a])/np.linalg.norm(self.positions[b]-self.positions[a])]))
        tensors = np.array([arm(i,(i+2)%3)-arm(i,(i+1)%3) for i in range(3)])
        exact = gauss_legendre_sky(12,24)
        k = exact.k
        kd = np.einsum("dj,ijl->dil",k,tensors)
        kdk = np.einsum("dil,dl->di",kd,k)
        pattern = 2*np.einsum("iab,jab->ij",tensors,tensors)-4*np.einsum("dia,dja->dij",kd,kd)+np.einsum("di,dj->dij",kdk,kdk)
        moment = lambda name:np.einsum("d,d,dij->ij",exact.weights/(4*np.pi),HARMONICS[name](*(-k).T),pattern)
        iso = moment((0,0))[0,0]
        self.assertAlmostEqual(iso/(.8*np.sum(tensors[0]**2)),1.,delta=1e-12)
        f = [1e-6]
        unit = sky_map_response([0.],f,sky((0,0),16),**self.options)[0,0]
        for name in HARMONICS:
            got = sky_map_response([0.],f,sky(name,16),**self.options)[0,0]/unit[0,0].real
            np.testing.assert_allclose(got,moment(name)/iso,atol=2e-3,err_msg=str(name))
            if name[0]%2:
                np.testing.assert_allclose(moment(name),0.,atol=1e-12)
        self.assertGreater(abs(moment((2,2))).max(),.05*iso)
        self.assertGreater(abs(moment((4,3))).max(),1e-3*iso)

    def test_finite_frequency_multipoles_and_convergence(self):
        """Against Gauss-Legendre sums of the single-wave response."""
        exact,f = gauss_legendre_sky(16,32),.03
        loop = [xyz_response([0.],f,frame=PolarizationFrame(u,v,k),**self.options)[0]
            for k,u,v in zip(exact.k,exact.u,exact.v)]
        power = np.array([a@a.conj().T for a in loop])/2
        for name in ((0,0),(1,0),(1,1),(2,2),(3,1),(5,2)):
            reference = np.einsum("d,d,dij->ij",exact.weights/(4*np.pi),HARMONICS[name](*(-exact.k).T),power)
            error = [abs(sky_map_response([0.],[f],sky(name,n),**self.options)[0,0]-reference).max() for n in (4,8,16)]
            scale = np.einsum("d,dii->",exact.weights/(4*np.pi),power).real/3
            self.assertLess(error[2],1e-3*scale)
            self.assertLess(error[2],.4*error[0])
        # Odd multipoles appear only through the imaginary cross spectra.
        dipole = sky_map_response([0.],[f],sky((1,0),16),**self.options)[0,0]
        self.assertGreater(abs(dipole.imag).max(),1e-3*scale)

    def test_monopole_is_the_isotropic_response(self):
        f = np.array([0.,1e-3,.02,.06])
        want = isotropic_xyz_response([0.,50.],f,sky=gauss_legendre_sky(24,48),**self.options)
        got = sky_map_response([0.,50.],f,sky((0,0),16),**self.options)
        for i in range(1,4):
            np.testing.assert_allclose(got[:,i],want[:,i],rtol=0,atol=2e-3*abs(want[:,i]).max())
        np.testing.assert_array_equal(got[:,0],0.)

    def test_polarized_maps(self):
        n = healpix_directions(4,"RING")
        k,u,v = polarization_bases(n,"galactic")
        north = FRAMES["galactic"][:,2]
        np.testing.assert_allclose(u@north,0.,atol=1e-15)
        self.assertTrue(np.all(v@north < 0))
        np.testing.assert_allclose(np.cross(u,v),k,atol=1e-14)
        one = np.zeros(192);one[57] = 48/np.pi  # unit flux in one pixel
        m = lambda **s:sky_map_response([0.],[.02],HealpixMap(one,"RING","equatorial",**s),**self.options)[0,0]
        a = directional_response([0.],[.02],n[57:58],**self.options)[0,0,0]
        outer = lambda c:np.outer(a@c,(a@c).conj())
        for stokes,c in ((dict(q=one),[1,0]),(dict(q=-one),[0,1]),(dict(u=one),[2**-.5,2**-.5]),
                (dict(v=one),[2**-.5,1j*2**-.5])):
            np.testing.assert_allclose(m(**stokes),outer(np.array(c)),rtol=0,atol=1e-12*abs(outer(np.array(c))).max())
        np.testing.assert_allclose(m(),(outer([1,0])+outer([0,1]))/2,rtol=0,atol=1e-12*abs(m()).max())

    def test_invalid_input(self):
        good = np.ones(48)
        for bad in ((good[:-1],"RING","equatorial"),(np.ones(24),"RING","equatorial"),(good,"ring","equatorial"),
                (good,"RING","icrs"),(good*np.nan,"RING","equatorial"),(good*1j,"RING","equatorial"),
                (np.ones(108),"NESTED","equatorial")):
            with self.assertRaises(ValueError):HealpixMap(*bad)
        with self.assertRaises(ValueError):HealpixMap(good,"RING","equatorial",q=good[:12])
        for bad in (0,2.,True):
            with self.assertRaises(ValueError):healpix_directions(bad,"RING")
        with self.assertRaises(ValueError):polarization_bases(np.array([[0.,0.,1.]]))
        with self.assertRaises(ValueError):polarization_bases(np.array([[0.,0.,2.]]))
        with self.assertRaises(ValueError):sky_map_response([0.],[-1.],sky((0,0),1),**self.options)
        with self.assertRaises(ValueError):sky_map_response([0.],[.01],good,**self.options)


if __name__ == "__main__":
    unittest.main()
