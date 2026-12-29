import unittest

import numpy as np

from lisa_tdi.broadband import SampledStrain, link_strain_response, xyz_strain_response
from lisa_tdi.ephemeris import C_M_S
from lisa_tdi.plane_wave import PolarizationFrame, xyz_response
from test_plane_wave import orbit


class BroadbandTests(unittest.TestCase):
    def setUp(self):
        self.positions = C_M_S*np.array([[3.,2.,4.],[11.,2.,4.],[5.,10.,4.]])
        self.cry = orbit(self.positions, C_M_S*np.array(
            [[1e-4,0,0],[1.01e-4,2e-6,-1e-6],[.98e-4,1e-6,3e-6]]))
        self.frame = PolarizationFrame([1,0,0],[0,1,0],[0,0,1])
        self.t = np.arange(100.,180.,.7)

    def test_exact_cubic_and_support(self):
        t = np.arange(-3.,4.)
        h = lambda x: np.column_stack((x**3-2*x, 2*x*x+3))
        dh = lambda x: np.column_stack((3*x*x-2,4*x))
        s = SampledStrain(h(t),start_s=-3,cadence_s=1,derivatives=dh(t))
        q = np.array([-.02,0.,.9,1.3,2.4,3.,3.1,-3.])
        d = np.array([.03,1e-13,.2,1.2,3.8,0.,.1,.1])
        result, v = s.mean_derivative(q,d)
        expected = np.column_stack((3*q*q-3*q*d+d*d-2,4*q-2*d))
        np.testing.assert_array_equal(v,[1,1,1,1,1,1,0,0])
        np.testing.assert_allclose(result[v],expected[v],atol=2e-14)
        self.assertTrue(np.isnan(result[~v]).all())

    def test_chirp_link_against_analytic_endpoints(self):
        h = lambda x: np.column_stack((np.cos(.025*x+.0003*x*x), np.sin(.04*x+.0002*x*x)))
        dh = lambda x: np.column_stack((-(.025+.0006*x)*np.sin(.025*x+.0003*x*x),
                                         (.04+.0004*x)*np.cos(.04*x+.0002*x*x)))
        # Independently use endpoint plane-wave equation for static positions.
        geo = orbit(self.positions)
        d = (self.positions[1]-self.positions[0])/C_M_S
        tau = np.linalg.norm(d)
        n=d/tau
        expected = ((h(self.t-tau-self.positions[0,2]/C_M_S)
                     -h(self.t-self.positions[1,2]/C_M_S)) @
                    np.array([n[0]**2-n[1]**2,2*n[0]*n[1]]))/(2*(1-n[2]))
        errors=[]
        for dt in (1.,.5,.25):
            grid=np.arange(-100.,200.+dt,dt)
            s=SampledStrain(h(grid),start_s=grid[0],cadence_s=dt,derivatives=dh(grid))
            obs=link_strain_response(self.t,geometry=geo,frame=self.frame,strain=s)
            y=obs.values[:,obs.channels.index("12")]
            errors.append(np.linalg.norm(y-expected)/np.linalg.norm(expected))
        self.assertLess(errors[-1],1e-7)
        self.assertGreater(errors[0]/errors[1],10)
        self.assertGreater(errors[1]/errors[2],10)

    def test_moving_xyz_many_modes(self):
        f=np.linspace(.005,.08,17)
        rng=np.random.default_rng(42)
        amps=rng.normal(size=(len(f),2))+1j*rng.normal(size=(len(f),2))
        expected=sum((xyz_response(self.t,x,geometry=self.cry,frame=self.frame,generation=2)
                      @a).real for x,a in zip(f,amps))
        errors=[]
        for dt in (1.,.5,.25):
            grid=np.arange(-100.,200.+dt,dt)
            carrier=np.exp(2j*np.pi*grid[:,None]*f)
            s=SampledStrain((carrier@amps).real,start_s=grid[0],cadence_s=dt,
                            derivatives=(carrier@(2j*np.pi*f[:,None]*amps)).real)
            result=xyz_strain_response(self.t,geometry=self.cry,frame=self.frame,strain=s,
                                       generation=2)
            self.assertTrue(result.valid.all())
            errors.append(np.linalg.norm(result.values-expected)/np.linalg.norm(expected))
        self.assertLess(errors[-1],1e-5)
        self.assertGreater(errors[0]/errors[1],8)
        self.assertGreater(errors[1]/errors[2],8)
        short=SampledStrain(np.ones((10,2)),start_s=100,cadence_s=1)
        result=xyz_strain_response(self.t,geometry=self.cry,frame=self.frame,strain=short,generation=2)
        self.assertFalse(result.valid.any())
        self.assertTrue(np.isnan(result.values).all())

    def test_parallel_link(self):
        grid=np.arange(-100.,300.)
        strain=SampledStrain(np.column_stack((np.sin(grid),np.cos(grid))),start_s=-100,cadence_s=1)
        frame=PolarizationFrame([0,1,0],[0,0,1],[1,0,0])
        response=link_strain_response(self.t,geometry=orbit(self.positions),frame=frame,strain=strain)
        np.testing.assert_array_equal(response.values[:,response.channels.index("12")],0)
        np.testing.assert_array_equal(response.values[:,response.channels.index("21")],0)
