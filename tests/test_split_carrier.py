# SPDX-License-Identifier: GPL-3.0-only
"""Split carrier xi/eta composition against explicitly nested affine equations."""
import os
import unittest

import numpy as np

from gw_core.time_varying_fourier import observe_time_varying_fourier
from lisa_tdi.optical_links import LINKS
from lisa_tdi.spectral_secondary import (SPLIT_CARRIER_CHANNELS as P,SplitCarrierCalibration,
    spectral_secondary_model,split_carrier_block,split_carrier_model)
from test_compiled_response import AET,BASIS,HAS_NATIVE,RATE,TAU,XYZ,fourier_operator,observation,table

BUDGET=dict(max_working_bytes=64_000_000,max_terms=1_000_000_000)
MOSAS=("12","21","13","31","23","32")
RNG=np.random.default_rng(7)
CALIBRATION=SplitCarrierCalibration(tuple(RNG.uniform(-.4,.4,18)),tuple(RNG.uniform(.7,1.3,6)))
UNIT=SplitCarrierCalibration((0.,)*18,(1.,)*6)


def nested_tdi(f,t,generation,rate,cal):
    """Literal published equations as nested functions of time.

    Each function returns (time, primitive) complex responses to a unit
    exp(2 pi i f t) mode. No sparse graph, combined coefficients, or
    accumulated path offsets are used.
    """
    gains=dict(zip([f"{k}_{m}" for k in ("sci","ref","tmi") for m in MOSAS],cal.clock_gains))
    ratio=dict(zip(MOSAS,cal.optical_ratios))

    def x(name,t):
        out=np.zeros((len(t),39),complex)
        out[:,P.index(name)]=np.exp(2j*np.pi*f*t)
        return out

    def delay(fn,receiver,sender,t):
        l=LINKS.index(f"{sender}{receiver}")
        return (1-rate[l])*fn(t-(TAU[l]+rate[l]*t))

    def third(i,j):
        return 6-i-j

    def sci(i,j,t):
        return (delay(lambda u:x(f"laser_{j}{i}",u),i,j,t)-x(f"laser_{i}{j}",t)
                +x(f"oms_sci_{i}{j}",t)-gains[f"sci_{i}{j}"]*x(f"clock_{i}",t))

    def ref(i,j,t):
        return (x(f"laser_{i}{third(i,j)}",t)-x(f"laser_{i}{j}",t)+x(f"backlink_{i}{j}",t)
                +x(f"oms_ref_{i}{j}",t)-gains[f"ref_{i}{j}"]*x(f"clock_{i}",t))

    def tmi(i,j,t):
        return (x(f"laser_{i}{third(i,j)}",t)-x(f"laser_{i}{j}",t)+x(f"backlink_{i}{j}",t)
                +x(f"oms_tmi_{i}{j}",t)-2*ratio[f"{i}{j}"]*x(f"tm_{i}{j}",t)
                -gains[f"tmi_{i}{j}"]*x(f"clock_{i}",t))

    def xi(i,j,t):
        return (sci(i,j,t)+(ref(i,j,t)-tmi(i,j,t))/2
                +delay(lambda u:(ref(j,i,u)-tmi(j,i,u))/2,i,j,t))

    def eta(i,j,t):
        if (i,j) in ((1,2),(2,3),(3,1)):
            return xi(i,j,t)+delay(lambda u:(ref(j,i,u)-ref(j,third(i,j),u))/2,i,j,t)
        return xi(i,j,t)+(ref(i,third(i,j),t)-ref(i,j,t))/2

    def beam(path,t):
        # path: receiver, sender, sender's sender, ...
        value=eta(path[0],path[1],t)
        if len(path)>2:
            value=value+delay(lambda u:beam(path[1:],u),path[0],path[1],t)
        return value

    rows=[]
    for i in (1,2,3):
        n=i%3+1;p=n%3+1
        plus,minus=((i,p,i,n,i),(i,n,i,p,i))
        if generation==2:
            plus,minus=((i,p,i,n,i,n,i,p,i),(i,n,i,p,i,p,i,n,i))
        rows.append(beam(plus,t)-beam(minus,t))
    return np.stack(rows,axis=1)


def modes(o,f,generation,rate,cal):
    t=(o.first_sample_index+np.arange(o.geometry.used_samples))*4.
    h=np.stack([nested_tdi(v,t,generation,rate,cal) for v in f])
    if o.channels==AET:
        h=np.einsum("ab,ftbc->ftac",BASIS,h)
    return np.einsum("it,fta->fia",fourier_operator(o),h.reshape(len(f),-1,39))


def scaled(a,ref):
    sd=np.sqrt(np.diag(ref))
    return np.max(abs(a-ref)/sd[:,None]/sd[None,:])


def run(o,f,measure,*,rate=RATE,generation=2,calibration=CALIBRATION,block=None,**kw):
    options=dict(calibration=calibration,primitive_channels=P,grid_zero_s=0.,generation=generation,
        model_id="affine split",spectral_measure_id="synthetic primitives",**BUDGET)|kw
    if block is None:
        return split_carrier_model(o,table(rate),f,measure,**options)
    return split_carrier_block(o,table(rate),f,measure,left=block[0],right=block[1],**options)


class SplitCarrierTests(unittest.TestCase):
    def setUp(self):
        if not HAS_NATIVE:
            if os.environ.get("LISA_TDI_REQUIRE_NATIVE")=="1":
                self.fail("both pinned native kernels required")
            self.skipTest("native kernels not installed")
        self.f=np.linspace(.001,.125,13)

    def test_every_primitive_and_complex_correlation(self):
        f=self.f
        rng=np.random.default_rng(11)
        power=rng.uniform(.1,2.,(len(f),39))*1e-40
        factor=np.zeros((len(f),39,40),complex);a=np.arange(39)
        share=np.linspace(.05,.6,39)
        factor[:,a,a]=np.sqrt(power*(1-share))
        factor[:,:,39]=np.sqrt(power*share)*np.exp(2j*np.pi*f[:,None]*np.linspace(-9.,9.,39))
        csd=factor@factor.conj().transpose(0,2,1)
        for generation in (1,2):
            for channels in (XYZ,AET):
                o=observation(channels)
                h=modes(o,f,generation,RATE,CALIBRATION)
                ref=np.einsum("fia,fab,fjb->ij",h,csd,h.conj()).real
                got=run(o,f,factor,generation=generation)
                error=scaled(got.covariance,ref)
                self.assertLess(error,3e-12)
                wrong=np.einsum("fia,fab,fjb->ij",h,csd.conj(),h.conj()).real
                self.assertGreater(scaled(wrong,ref),.01)
                print(f"split TDI-{generation} {channels}: scaled full-CSD error={error:.3e}")
        # Each primitive separately, so that a dominant driver cannot hide
        # an incorrect sign, epoch or calibration on another one.
        worst=laser=0.
        for d in range(39):
            w=np.zeros((len(f),39));w[:,d]=power[:,d]
            ref=np.einsum("fia,f,fja->ij",h[:,:,d:d+1],w[:,d],h[:,:,d:d+1].conj()).real
            got=run(o,f,w).covariance
            if P[d] in ("laser_21","laser_13","laser_32"):
                self.assertTrue(np.all(got==0.))
                continue
            peak=np.max(np.diag(ref))
            if d<6:
                # A near-cancelled residual (1e-6 of the laser amplitude)
                # cannot keep relative accuracy in binary64. Bound its error
                # relative to the laser itself: covariance error 2*r*e.
                self.assertLess(peak,1e-10*w[:,d].sum())
                amplitude=np.max(abs(got-ref))/np.sqrt(peak*w[:,d].sum())
                self.assertLess(amplitude,1e-12)
                laser=max(laser,amplitude)
            else:
                worst=max(worst,np.max(abs(got-ref))/peak)
        self.assertLess(worst,3e-12)
        print(f"split kept-laser amplitude error per unit laser={laser:.3e}")
        print(f"split single-primitive maximum peak-scaled error={worst:.3e}")
        # Joint likelihood of the correlated model.
        got=run(o,f,factor);ref=np.einsum("fia,fab,fjb->ij",h,csd,h.conj()).real
        obs=observe_time_varying_fourier(rng.standard_normal((16,3))*1e-20,o,**BUDGET)
        sd=np.sqrt(np.diag(ref));n=ref/sd[:,None]/sd[None,:];z=obs.coefficients/sd
        nll=.5*(len(z)*np.log(2*np.pi)+2*np.log(sd).sum()+np.linalg.slogdet(n)[1]+z@np.linalg.solve(n,z))
        self.assertAlmostEqual(got.nll(obs,**BUDGET),nll,delta=1e-8)
        # Tiles.
        full=np.empty_like(got.covariance)
        for l in ((0,1),(1,2)):
            for r in ((0,1),(1,2)):
                b=run(o,f,factor,block=(l,r))
                self.assertTrue(b.matches(got))
                full[b.row_slice,b.column_slice]=b.covariance
        np.testing.assert_array_equal(full,got.covariance)

    def test_reduced_topology_limit(self):
        o=observation(AET)
        w=np.random.default_rng(3).uniform(.1,2.,(len(self.f),12))*1e-40
        full=np.zeros((len(self.f),39))
        for l,link in enumerate(LINKS):
            full[:,P.index(f"oms_sci_{link[::-1]}")]=w[:,l]
            full[:,P.index(f"tm_{link[::-1]}")]=w[:,6+l]
        ref=spectral_secondary_model(o,table(RATE),self.f,w,grid_zero_s=0.,generation=2,
            model_id="affine split",spectral_measure_id="synthetic primitives",**BUDGET)
        got=run(o,self.f,full,calibration=UNIT)
        self.assertLess(scaled(got.covariance,ref.covariance),1e-13)
        self.assertNotEqual(got.response_sha256,ref.response_sha256)

    def test_laser_suppression_by_generation(self):
        o=observation(XYZ)
        w=np.zeros((len(self.f),39));w[:,:6]=1.
        rms={}
        for name,rate in (("static",np.zeros(6)),("moving",1e-3*RATE)):
            for generation in (1,2):
                c=run(o,self.f,w,rate=rate,generation=generation).covariance
                rms[name,generation]=np.sqrt(np.max(np.diag(c)))
        self.assertLess(rms["static",1],1e-11)
        self.assertLess(rms["static",2],1e-11)
        self.assertGreater(rms["moving",1],1e-9)
        self.assertLess(rms["moving",2],1e-3*rms["moving",1])
        print("split laser residual rms per unit laser rms:",
              {f"{k[0]} TDI-{k[1]}":f"{v:.2e}" for k,v in rms.items()})

    def test_identity_and_invalid_input(self):
        o=observation(AET);w=np.ones((len(self.f),39))*1e-40
        base=run(o,self.f,w)
        self.assertEqual(base.latent_channels,P)
        self.assertNotEqual(base.response_sha256,run(o,self.f,w,calibration=UNIT).response_sha256)
        self.assertFalse(base.covariance.flags.writeable)
        for bad in (w[:,:12],w[1:],-w,w*np.nan,w[:,:,None][:,:,:0]):
            with self.assertRaises(ValueError):run(o,self.f,bad)
        with self.assertRaises(ValueError):run(o,self.f,w,primitive_channels=P[::-1])
        with self.assertRaises(ValueError):run(o,self.f,w,calibration=None)
        with self.assertRaises(MemoryError):run(o,self.f,w,max_working_bytes=64)
        with self.assertRaises(ValueError):run(o,self.f,w,max_terms=1)
        for gains,ratios in ((np.zeros(17),np.ones(6)),(np.zeros(18),np.zeros(6)),
                             (np.full(18,np.inf),np.ones(6)),(np.zeros(18),np.ones(6)*1j)):
            with self.assertRaises(ValueError):SplitCarrierCalibration(gains,ratios)


if __name__=="__main__":
    unittest.main()
