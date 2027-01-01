# SPDX-License-Identifier: GPL-3.0-only
"""Ranging noise times laser noise or beatnotes, against nested delays."""
import os
import unittest
from unittest import mock

import numpy as np

from lisa_tdi.optical_links import LINKS
from lisa_tdi.ranging_noise import (MOSAS,RETAINED,_adjacent,_delays,_laser_tails,_phases,_steps,
    ranging_beatnote_csd,ranging_laser_csd)
from lisa_tdi.spectral_secondary import LaserLocking,RangingError,SplitCarrierCalibration
from test_compiled_response import AET,BASIS,HAS_NATIVE,TAU,XYZ,fourier_operator,observation


def nested(beat,noise,t,generation=2):
    """XYZ from literal measurements beat(kind, mosa, t), with noisy delays.

    noise(link, t) returns the delay error and its time derivative.
    """
    def delay(fn,a,t):
        l=LINKS.index(a[::-1]);n,slope=noise(l,t)
        return (1-slope)*fn(t-TAU[l]-n)

    def eta(a,t):
        b=a[::-1]
        half=lambda c,u:(beat("ref",c,u)-beat("tmi",c,u))/2
        extra=lambda c,u:(beat("ref",c,u)-beat("ref",_adjacent(c),u))/2
        y=beat("sci",a,t)+half(a,t)+delay(lambda u:half(b,u),a,t)
        return y+delay(lambda u:extra(b,u),a,t) if a in RETAINED else y-extra(a,t)

    def beam(path,t):
        a=f"{path[0]}{path[1]}";y=eta(a,t)
        return y if len(path)==2 else y+delay(lambda u:beam(path[1:],u),a,t)
    out=[]
    for i in (1,2,3):
        n=i%3+1;p=n%3+1
        plus,minus=((i,p,i,n,i),(i,n,i,p,i)) if generation==1 else ((i,p,i,n,i,n,i,p,i),(i,n,i,p,i,p,i,n,i))
        out.append(beam(plus,t)-beam(minus,t))
    return np.stack(out,-1)


def wave(link,frequency,size):
    """Complex delay error on one link: its first order isolates one product."""
    def noise(l,t):
        n=size*np.exp(2j*np.pi*frequency*t)*(l==link)
        return n,2j*np.pi*frequency*n
    return noise


def first_order(beat,link,frequency,t,generation):
    up,down=(nested(beat,wave(link,frequency,s),t,generation) for s in (1e-3,-1e-3))
    return (up-down)/2e-3


class RangingNoiseTests(unittest.TestCase):
    def test_products_against_nested_delays(self):
        t=np.array([100.,137.])
        worst=0.
        for name,generation in ((None,1),(None,2),("N1-12",2),("N4-23",2)):
            lock=name and LaserLocking.standard(name)
            beams=dict(zip(MOSAS,lock.beams if lock else ("cavity",)*6))
            steps=_steps(generation)
            for laser,link,f_laser,f_range in ((0,0,.31,-.27),(4,3,-.083,.11),(0,5,.7,.05),(4,4,.02,.013)):
                def light(a,u):
                    if beams[a]=="cavity":
                        return np.exp(2j*np.pi*f_laser*u)*(MOSAS[laser]==a)
                    if beams[a]=="distant":
                        return light(a[::-1],u-TAU[LINKS.index(a[::-1])])
                    return light(_adjacent(a),u)

                def beat(kind,a,u):
                    if kind=="sci":
                        return light(a[::-1],u-TAU[LINKS.index(a[::-1])])-light(a,u)
                    return light(_adjacent(a),u)-light(a,u)
                want=first_order(beat,link,f_range,t,generation)
                f=f_laser+f_range;d=_delays(TAU)
                tails=_laser_tails(np.array([f_laser]),d,lock,steps)[:,0,laser]
                part=_phases(np.array([f]),d,steps)[0]*tails
                got=np.zeros(3,complex)
                for (row,_,beam,n),v in zip(steps,part):
                    got[row]+=v*(LINKS.index(beam[n][::-1])==link)
                scale=max(np.max(abs(part)),1e-3)
                worst=max(worst,np.max(abs(want-got*np.exp(2j*np.pi*f*t)[:,None]))/scale)
        self.assertLess(worst,1e-4)
        print(f"ranging times laser, against nested delays: {worst:.1e}")

    def test_beatnotes_against_nested_delays(self):
        g=np.random.default_rng(61).uniform(-.3,.3,18)
        gains=dict(zip([(k,a) for k in ("sci","ref","tmi") for a in MOSAS],g))
        beat=lambda kind,a,u:gains[kind,a]+0*u
        f=np.array([.012,.05]);t=np.array([100.])
        for generation in (1,2):
            ref=np.zeros((2,3,3),complex);power=np.arange(1.,7.)
            for k,v in enumerate(f):
                for link in range(6):
                    y=first_order(beat,link,v,t,generation)[0]
                    ref[k]+=power[link]*np.outer(y,y.conj())
            got=ranging_beatnote_csd(f,TAU,lambda x:np.tile(power,(len(x),1)),g,generation=generation,channels=XYZ)
            self.assertLess(np.max(abs(got-ref))/np.max(abs(ref)),1e-6)
        self.assertTrue(np.all(ranging_beatnote_csd(f,TAU,np.ones_like,np.zeros(18))==0))

    def test_white_noises_and_convergence(self):
        f=np.array([.004,.02,.06])
        options=dict(nyquist_hz=2.,channels=AET)
        flat=lambda v:lambda x:np.full(x.shape,v)
        a,b=(ranging_laser_csd(f,TAU,flat(3.),flat(5.),nodes=n,**options) for n in (4000,8000))
        self.assertLess(np.max(abs(a-b))/np.max(abs(b)),1e-3)
        np.testing.assert_allclose(ranging_laser_csd(f,TAU,flat(6.),flat(5.),nodes=4000,**options),2*a)
        np.testing.assert_allclose(a,a.conj().transpose(0,2,1),atol=1e-12*np.max(abs(a)))
        self.assertGreater(np.min(np.linalg.eigvalsh(a)),0)
        each=np.zeros_like(a)
        for link in range(6):
            each+=ranging_laser_csd(f,TAU,lambda x:np.broadcast_to(3.*np.eye(6)[link],x.shape+(6,)),flat(5.),nodes=4000,**options)
        np.testing.assert_allclose(each,a,atol=1e-12*np.max(abs(a)))

    def test_invalid_input(self):
        f=np.array([.01]);one=np.ones_like
        good=dict(nyquist_hz=2.,nodes=100)
        for bad in (dict(nyquist_hz=0.),dict(nodes=1),dict(channels=("A",)),dict(generation=3),dict(nyquist_hz=.001)):
            with self.assertRaises(ValueError):ranging_laser_csd(f,TAU,one,one,**(good|bad))
        with self.assertRaises(ValueError):ranging_laser_csd(f,-TAU,one,one,**good)
        with self.assertRaises(ValueError):ranging_laser_csd(f*1j,TAU,one,one,**good)
        with self.assertRaises(ValueError):ranging_laser_csd(f,TAU,lambda x:-x,one,**good)
        with self.assertRaises(ValueError):ranging_beatnote_csd(f,TAU,one,np.zeros(6))

    def test_native_agrees_with_reference(self):
        if not HAS_NATIVE:
            if os.environ.get("LISA_TDI_REQUIRE_NATIVE")=="1":
                self.fail("native extension required")
            self.skipTest("native extension not installed")
        from lisa_tdi import native_ranging_noise as native
        arm=np.mean(TAU)
        # Low frequency, ordinary frequencies and two TDI zeros.
        f=np.array([1e-4,.003,.02,1/(4*arm),.05,1/(2*arm)])
        slope=np.arange(1.,7.)
        ranging=lambda x:(x[...,None]<1.3)/(.01+x[...,None]+.1*slope)
        laser=lambda x:1./(.1+x[:,None]*slope)
        for name,generation in ((None,1),(None,2),("N1-12",2),("N4-23",2),("N6-31",1)):
            options=dict(nyquist_hz=2.,nodes=1500,generation=generation,locking=name and LaserLocking.standard(name))
            for channels in (AET,XYZ):
                ref=ranging_laser_csd(f,TAU,ranging,laser,channels=channels,**options)
                got=native.ranging_laser_csd_native(f,TAU,ranging,laser,channels=channels,**options)
                sd=np.sqrt(np.einsum("fii->fi",ref).real)
                self.assertLess(np.max(abs(got-ref)/sd[:,:,None]/sd[:,None]),1e-10)
            with mock.patch.object(native,"BLOCK_NODES",400),mock.patch.object(native,"BLOCK_PRODUCTS",900):
                split=native.ranging_laser_csd_native(f,TAU,ranging,laser,channels=XYZ,workers=3,**options)
            self.assertEqual(got.tobytes(),split.tobytes())
        one=np.ones_like
        good=dict(nyquist_hz=2.,nodes=100)
        for bad in (dict(nyquist_hz=0.),dict(nodes=1),dict(channels=("A",)),dict(generation=3),dict(workers=0)):
            with self.assertRaises(ValueError):native.ranging_laser_csd_native(f,TAU,one,one,**(good|bad))
        with self.assertRaises(ValueError):native.ranging_laser_csd_native(f,-TAU,one,one,**good)
        with self.assertRaises(ValueError):native.ranging_laser_csd_native(f,TAU,lambda x:-x,one,**good)

    def test_slow_noise_is_a_random_bias(self):
        """Ranging noise far slower than the band acts as constant biases."""
        if not HAS_NATIVE:
            if os.environ.get("LISA_TDI_REQUIRE_NATIVE")=="1":
                self.fail("both pinned native kernels required")
            self.skipTest("native kernels not installed")
        from test_split_carrier import run
        from lisa_tdi.spectral_secondary import SPLIT_CARRIER_CHANNELS as P
        o=observation(AET);f=np.linspace(.001,.125,63);df=f[1]-f[0]
        bias,width=1e-5,4e-5
        laser=np.array([p.startswith("laser") for p in P])
        w=np.tile(laser*df,(len(f),1))
        want=0.
        for unit in np.eye(6):
            cal=SplitCarrierCalibration((0.,)*18,(1.,)*6,ranging=RangingError(bias*unit))
            want=want+run(o,f,w,rate=np.zeros(6),calibration=cal).covariance
        csd=ranging_laser_csd(f,TAU,lambda x:bias**2/width*(x<width),lambda x:np.ones_like(x),
                              nyquist_hz=.2,nodes=40000,channels=AET)
        t=(o.first_sample_index+np.arange(o.geometry.used_samples))*4.
        a=fourier_operator(o).reshape(-1,len(t),3)
        h=np.einsum("itc,ft->fic",a,np.exp(2j*np.pi*f[:,None]*t))
        got=np.einsum("fic,fcd,fjd->ij",h,csd,h.conj()).real*df
        sd=np.sqrt(np.diag(want))
        self.assertLess(np.max(abs(got-want)/sd[:,None]/sd),1e-3)


if __name__=="__main__":
    unittest.main()
