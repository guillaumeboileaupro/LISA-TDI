# SPDX-License-Identifier: GPL-3.0-only
import unittest

import numpy as np

from gw_core.contracts import FrequencyAxis
from lisa_tdi.michelson import (Measurement, michelson_xyz, michelson_paths,
                                path_links, static_michelson_transfer)
from lisa_tdi.optical_links import LINKS, optical_xyz_transfer
from lisa_tdi.retarded import TabulatedDelays, retarded_chain, fractional_samples


class TestRetardedMichelson(unittest.TestCase):
    def test_noncommuting_affine_delays_and_chain_rule(self):
        t = np.array([-100., 1000.])
        a = np.array([8., 8.1, 8.4, 8.3, 8.2, 8.5])
        b = np.array([.0001, .0002, -.0003, -.0001, 0., .0002])
        delays = TabulatedDelays(t,a[None,:]+t[:,None]*b,b[None,:]+np.zeros((2,6)))
        q = np.array([0., 10., 50.])
        d,jac = retarded_chain(delays,q,("12","13"))
        # Explicit nested affine maps, not another call to the chain routine.
        expected = (1-b[2])*((1-b[0])*q-a[0])-a[2]
        np.testing.assert_allclose(q-d,expected,rtol=0,atol=2e-14)
        np.testing.assert_allclose(jac,(1-b[0])*(1-b[2]),atol=1e-15,rtol=0)
        reverse,_ = retarded_chain(delays,q,("13","12"))
        self.assertGreater(np.max(abs(d-reverse)),.001)
        with self.assertRaises(ValueError):
            delays.at("12",np.array([-101.]))

    def test_fractional_stencil_and_boundary(self):
        x = np.arange(32.)**3
        q = np.array([-1.,0.,.5,6.125,12.875,31.,31.5])
        y,ok = fractional_samples(x,q,degree=7)
        np.testing.assert_array_equal(ok,[False,True,False,True,True,True,False])
        np.testing.assert_allclose(y[ok],q[ok]**3,rtol=1e-13)
        self.assertTrue(np.all(np.isnan(y[~ok])))

    def test_delay_precision_does_not_depend_on_record_length(self):
        tail = np.random.default_rng(3).normal(size=400)
        long = np.concatenate((np.zeros(2**18),tail))
        shift = -33.123456789-1e-3*np.arange(200)
        base = np.arange(150,350)
        a,ok = fractional_samples(tail,shift,degree=15,base=base)
        b,_ = fractional_samples(long,shift,degree=15,base=base+2**18)
        self.assertTrue(ok.all())
        np.testing.assert_array_equal(a,b)
        absolute,_ = fractional_samples(long,base+2**18+shift,degree=15)
        self.assertGreater(np.max(abs(absolute-a)),1e-12)
        with self.assertRaises(ValueError):
            fractional_samples(tail,shift,degree=15,base=base+.5)

    def test_paths_and_static_equal_arm_limit(self):
        self.assertEqual(michelson_paths(1,2),((1,3,1,2,1,2,1,3,1),(1,2,1,3,1,3,1,2,1)))
        f = np.geomspace(1e-4,.08,41)
        tau = 8.33
        first = optical_xyz_transfer(FrequencyAxis(tuple(f)),tau)
        np.testing.assert_allclose(static_michelson_transfer(f,np.full(6,tau),generation=1),
                                   first,atol=2e-14,rtol=1e-12)
        second = first*(-np.expm1(-8j*np.pi*f*tau))[:,None,None]
        np.testing.assert_allclose(static_michelson_transfer(f,np.full(6,tau),generation=2),
                                   second,atol=2e-14,rtol=1e-12)

    def test_static_low_frequency_scaling(self):
        f = np.array([1e-15,2e-15,1e-14])
        tau = np.array([8.1,8.2,8.4,8.3,8.5,8.6])
        first = static_michelson_transfer(f,tau,generation=1)
        second = static_michelson_transfer(f,tau,generation=2)
        b = tau[0]+tau[1]
        a = tau[2]+tau[3]
        np.testing.assert_allclose(abs(first[:,0,3]),2*np.pi*f*b,rtol=1e-12,atol=0)
        np.testing.assert_allclose(abs(second[:,0,3]),(2*np.pi*f)**2*b*(a+b),rtol=1e-12,atol=0)

    def test_sampled_cross_spectra_and_transfer_zeros(self):
        """One full period of link modes: no window leakage, exact zero bins."""
        from gw_core.contracts import SampleAxis
        from gw_core.periodogram import Observable, periodogram
        n,fs,lead = 1024,2.,160
        f = np.fft.rfftfreq(n,1/fs)
        bins = np.arange(4,80)
        rng = np.random.default_rng(5)
        c = np.zeros((len(f),6),complex)
        c[bins] = rng.normal(size=(len(bins),6))+1j*rng.normal(size=(len(bins),6))
        x = np.fft.irfft(c,n=n,axis=0)[np.arange(-lead,n+24)%n]
        zero = n/fs/(4*15)
        for tau in (np.full(6,zero),np.array([8.1,8.2,8.4,8.3,8.5,8.6])):
            table = TabulatedDelays(np.array([-200.,n/fs+20]),np.tile(tau,(2,1)),np.zeros((2,6)))
            for generation in (1,2):
                r = michelson_xyz(x,start_s=-lead/fs,cadence_s=1/fs,delays=table,generation=generation,
                                  observable=Measurement.FRACTIONAL_FREQUENCY,degree=31)
                p = periodogram(r.xyz[lead:lead+n],SampleAxis(fs,n),("X","Y","Z"),
                                Observable.FRACTIONAL_FREQUENCY).spectrum.values[bins]
                y = np.einsum("fij,fj->fi",static_michelson_transfer(f[bins],tau,generation=generation),c[bins])
                expected = 2/(fs*n)*y[:,:,None]*y[:,None,:].conj()
                np.testing.assert_allclose(p,expected,rtol=0,atol=1e-10*abs(expected).max())
                self.assertGreater(abs(p.imag).max(),.1*abs(p).max())
                if np.ptp(tau)==0:
                    at_zero = bins%(15 if generation==2 else 30)==0
                    self.assertGreaterEqual(at_zero.sum(),2)
                    self.assertLess(abs(p[at_zero]).max(),1e-18*abs(p).max())

    def test_interpolation_convergence_in_band(self):
        n = 256
        omega = 2*np.pi*.16
        x = np.cos(omega*np.arange(n)+.7)
        q = np.arange(32.,220.)+.37
        exact = np.cos(omega*q+.7)
        errors = []
        for degree in (3,7,15):
            y,ok = fractional_samples(x,q,degree=degree)
            self.assertTrue(ok.all())
            errors.append(np.max(abs(y-exact)))
        self.assertLess(errors[1],errors[0]/10)
        self.assertLess(errors[2],errors[1]/50)

    def test_static_nonreciprocal_laser_cancellation(self):
        f = np.geomspace(1e-4,.08,41)
        tau = np.array([8.1,8.2,8.4,8.3,8.5,8.6])
        # Each link measurement = delayed sender laser - receiver laser.
        lasers = np.zeros((len(f),6,3),complex)
        for j,link in enumerate(LINKS):
            s,r = map(int,link)
            lasers[:,j,s-1] = np.exp(-2j*np.pi*f*tau[j])
            lasers[:,j,r-1] = -1.
        for generation in (1,2):
            w = static_michelson_transfer(f,tau,generation=generation)
            np.testing.assert_allclose(w@lasers,0,atol=2e-14,rtol=0)

    def test_affine_flexing_first_order_suppression_and_doppler(self):
        n = 4096
        cadence = .25
        t = np.arange(n)*cadence
        d0 = np.array([8.1,8.2,8.4,8.3,8.5,8.6])
        frequency = np.array([.016,.023,.031])
        def laser(i,q):
            return np.sin(2*np.pi*frequency[i]*q+.4*i)
        rms = []
        for scale in (1.,.5,.25):
            rate = scale*np.array([1.,2.,-3.,-1.,2.,-2.])*1e-4
            grid = np.array([-100.,t[-1]+1])
            model = TabulatedDelays(grid,d0[None,:]+grid[:,None]*rate, np.tile(rate,(2,1)))
            links = np.empty((n,6))
            for j,link in enumerate(LINKS):
                s,r = (int(k)-1 for k in link)
                tau = d0[j]+rate[j]*t
                links[:,j] = (1-rate[j])*laser(s,t-tau)-laser(r,t)
            first = michelson_xyz(links,start_s=0.,cadence_s=cadence,delays=model,
                                  generation=1,observable=Measurement.FRACTIONAL_FREQUENCY)
            second = michelson_xyz(links,start_s=0.,cadence_s=cadence,delays=model,
                                   generation=2,observable=Measurement.FRACTIONAL_FREQUENCY)
            mask = first.valid[:,0]&second.valid[:,0]
            direct = []
            for path in michelson_paths(1,2):
                # Compose the affine retarded maps independently.
                a,b = 1.,0.
                for link in path_links(path):
                    j = LINKS.index(link)
                    a,b = (1-rate[j])*a,(1-rate[j])*b-d0[j]
                direct.append(a*laser(0,a*t[mask]+b))
            expected = direct[0]-direct[1]
            np.testing.assert_allclose(second.xyz[mask,0],expected,atol=2e-12,rtol=0)
            rms.append((np.std(first.xyz[mask,0]),np.std(second.xyz[mask,0])))
            if scale == 1.:
                naive = michelson_xyz(links,start_s=0.,cadence_s=cadence,delays=model,
                                      generation=2,observable=Measurement.PHASE)
                self.assertGreater(np.std(naive.xyz[mask,0]),20*np.std(second.xyz[mask,0]))
        # Linear residual for TDI-1 and quadratic for TDI-2 as the rates halve.
        for i in (0,1):
            self.assertAlmostEqual(rms[i][0]/rms[i+1][0],2.,delta=.1)
            self.assertAlmostEqual(rms[i][1]/rms[i+1][1],4.,delta=.25)

    def test_sampled_phase_sinusoid_matches_static_transfer(self):
        n = 2048
        t = np.arange(n)*.25
        f = .047
        tau = np.array([8.11,8.21,8.41,8.31,8.51,8.61])
        model = TabulatedDelays(np.array([-100.,t[-1]+1]),np.tile(tau,(2,1)),np.zeros((2,6)))
        amplitude = np.exp(.3j*np.arange(6))
        x = (np.exp(2j*np.pi*f*t[:,None])*amplitude).real
        out = michelson_xyz(x,start_s=0.,cadence_s=.25,delays=model,
                            generation=2,observable=Measurement.PHASE)
        expected = (np.exp(2j*np.pi*f*t[:,None])
                    *(static_michelson_transfer(np.array([f]),tau,generation=2)[0]@amplitude)).real
        np.testing.assert_allclose(out.xyz[out.valid],expected[out.valid],rtol=0,atol=1e-12)
        self.assertFalse(out.valid[0].any())
        self.assertTrue(out.valid[n//2].all())
