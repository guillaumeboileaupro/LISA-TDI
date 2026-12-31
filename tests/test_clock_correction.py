# SPDX-License-Identifier: GPL-3.0-only
"""Sideband clock correction against nested equations and clock cancellation."""
from dataclasses import replace
import os
import unittest

import numpy as np

from lisa_tdi.optical_links import LINKS
from lisa_tdi.retarded import TabulatedDelays
from lisa_tdi.spectral_secondary import (SPLIT_CARRIER_CHANNELS,SPLIT_SIDEBAND_CHANNELS as P,
    BeatnoteDrift,SidebandCalibration,SplitCarrierCalibration,split_carrier_block,split_carrier_model)
from test_compiled_response import AET,BASIS,HAS_NATIVE,RATE,TAU,XYZ,fourier_operator,observation,table

BUDGET=dict(max_working_bytes=64_000_000,max_terms=2_000_000_000)
MOSAS=("12","21","13","31","23","32")
ROWS=[f"{k}_{m}" for k in ("sci","ref","tmi","sci_sb","ref_sb") for m in MOSAS]
RETAINED=("12","23","31")
adjacent=lambda m:m[0]+next(s for s in "123" if s not in m)


def calibration(rate=np.zeros(6),clock=np.zeros(3)):
    """Beatnotes from emitted frequencies, optionally Doppler and clock shifted."""
    laser=dict(zip(MOSAS,(0.,.031,.017,-.023,.029,-.013)))
    m=dict(zip(MOSAS,(.24,.2401,.2401,.24,.24,.2401)))
    q=lambda s:clock[int(s)-1]
    sideband=lambda x:laser[x]+m[x]*(1+q(x[0]))
    gains=[]
    for name in ROWS:
        kind,x=name.rsplit("_",1)
        beam=sideband if kind.endswith("sb") else laser.get
        d=rate[LINKS.index(x[::-1])]
        other=(1-d)*(1+beam(x[::-1]))-1 if kind.startswith("sci") else beam(adjacent(x))
        gains.append((other-beam(x))/(1+q(x[0])))
    return SidebandCalibration(gains,[1+laser[x] for x in MOSAS],[m[x] for x in MOSAS])


def nested(f,t,generation,rate,cal):
    d=cal.drift
    rates=dict(zip(ROWS,d.clock_gain_rates if d else (0.,)*30));origin=d.reference_s if d else 0.
    known=1. if d and d.tracked else 0.
    base=dict(zip(ROWS,cal.clock_gains))
    gain=lambda name,t:(base[name]+rates[name]*(t-origin))[:,None]
    used=lambda name,t:(base[name]+known*rates[name]*(t-origin))[:,None]
    ratio=dict(zip(MOSAS,cal.optical_ratios))
    m=dict(zip(MOSAS,cal.modulation_ratios))

    def x(name,t):
        out=np.zeros((len(t),57),complex);out[:,P.index(name)]=np.exp(2j*np.pi*(f+shift)*t);return out

    r=cal.ranging
    bias=np.array(r.biases_s if r else (0.,)*6);slope=np.array(r.rates if r else (0.,)*6)
    start=r.reference_s if r else 0.

    def receive(fn,mosa,t):
        l=LINKS.index(mosa[::-1])
        return (1-rate[l])*fn(t-(TAU[l]+rate[l]*t))

    def measured(l,t):
        return TAU[l]+rate[l]*t+bias[l]+slope[l]*(t-start)

    def delay(fn,mosa,t):
        l=LINKS.index(mosa[::-1])
        return (1-rate[l]-slope[l])*fn(t-measured(l,t))

    beams=dict(zip(MOSAS,cal.locking.beams)) if cal.locking else {}

    def carrier(a,t):
        # A locked laser solves "beatnote of kind SCI or REF = 0" for itself.
        y=x(f"laser_{a}",t);lock=beams.get(a,"cavity")
        if lock=="cavity":
            return y
        if lock=="distant":
            kind="sci";y=y+receive(lambda u:carrier(a[::-1],u),a,t)
        else:
            kind="ref";y=y+carrier(adjacent(a),t)+x(f"backlink_{a}",t)
        return y+x(f"oms_{kind}_{a}",t)-gain(f"{kind}_{a}",t)*x(f"clock_{a[0]}",t)

    sideband=lambda a,t:carrier(a,t)+m[a]*(x(f"clock_{a[0]}",t)+x(f"modulation_{a}",t))

    lags=cal.filtering.lags_s if cal.filtering else (0.,)
    taps=cal.filtering.coefficients if cal.filtering else (1.,)
    shift=cal.filtering.shift_hz if cal.filtering else 0.

    def beat(kind,a,t):
        # Sampling at multiples of 1/shift removes exp(2 pi i shift t); the
        # processing then interpolates the folded, slow signal.
        y=sum(h*unfiltered(kind,a,t-lag) for h,lag in zip(taps,lags))
        return y*np.exp(-2j*np.pi*shift*t)[:,None] if shift else y

    def unfiltered(kind,a,t):
        beam=sideband if kind.endswith("sb") else carrier
        if kind.startswith("sci"):
            y=receive(lambda u:beam(a[::-1],u),a,t)
        else:
            y=beam(adjacent(a),t)+x(f"backlink_{a}",t)
        y=y-beam(a,t)+x(f"oms_{kind}_{a}",t)-gain(f"{kind}_{a}",t)*x(f"clock_{a[0]}",t)
        return y-2*ratio[a]*x(f"tm_{a}",t) if kind=="tmi" else y

    def eta(a,t):
        b=a[::-1]
        half=lambda c,u:(beat("ref",c,u)-beat("tmi",c,u))/2
        y=beat("sci",a,t)+half(a,t)+delay(lambda u:half(b,u),a,t)
        if a in RETAINED:
            return y+delay(lambda u:(beat("ref",b,u)-beat("ref",adjacent(b),u))/2,a,t)
        return y+(beat("ref",adjacent(a),t)-beat("ref",a,t))/2

    def difference(a,t):
        b=a[::-1]
        reference=lambda c,u:beat("ref_sb",c,u)-beat("ref",c,u)
        y=beat("sci_sb",a,t)-beat("sci",a,t)
        if b not in RETAINED:
            y=y-delay(lambda u:reference(adjacent(b),u),a,t)
        if a not in RETAINED:
            y=y+reference(adjacent(a),t)
        return y/m[b]

    # Clock coupling of eta written from beatnotes, not from native terms:
    # REF minus TMI gains, and the retained-laser REF combination.
    def receiver(a,t):
        y=-used(f"sci_{a}",t)-(used(f"ref_{a}",t)-used(f"tmi_{a}",t))/2
        return y if a in RETAINED else y-(used(f"ref_{adjacent(a)}",t)-used(f"ref_{a}",t))/2

    def sender(a,t):
        b=a[::-1]
        y=-(used(f"ref_{b}",t)-used(f"tmi_{b}",t))/2
        return y-(used(f"ref_{b}",t)-used(f"ref_{adjacent(b)}",t))/2 if a in RETAINED else y

    def beam(path,t):
        a=f"{path[0]}{path[1]}"
        links=[f"{i}{j}" for i,j in zip(path,path[1:])]
        # Couplings at the emission epochs of the remaining path.
        remaining=0.;u=t
        for n,b in enumerate(links):
            l=LINKS.index(b[::-1])
            if n:
                remaining=remaining+receiver(b,u)
            u=u-measured(l,u)
            remaining=remaining+sender(b,u)
        y=eta(a,t)-remaining*difference(a,t)
        return y if len(path)==2 else y+delay(lambda u:beam(path[1:],u),a,t)

    rows=[]
    for i in (1,2,3):
        n=i%3+1;p=n%3+1
        plus,minus=((i,p,i,n,i),(i,n,i,p,i)) if generation==1 else ((i,p,i,n,i,n,i,p,i),(i,n,i,p,i,p,i,n,i))
        rows.append(beam(plus,t)-beam(minus,t))
    return np.stack(rows,1)


def run(o,f,w,cal,*,rate=RATE,generation=2,block=None,channels=P):
    options=dict(calibration=cal,primitive_channels=channels,grid_zero_s=0.,generation=generation,
        model_id="affine sidebands",spectral_measure_id="synthetic",**BUDGET)
    if block:
        return split_carrier_block(o,table(rate),f,w,left=block[0],right=block[1],**options)
    return split_carrier_model(o,table(rate),f,w,**options)


class ClockCorrectionTests(unittest.TestCase):
    def setUp(self):
        if not HAS_NATIVE:
            if os.environ.get("LISA_TDI_REQUIRE_NATIVE")=="1":
                self.fail("both pinned native kernels required")
            self.skipTest("native kernels not installed")
        self.f=np.linspace(.001,.125,11)

    def test_all_primitives_against_nested_equations(self):
        rng=np.random.default_rng(12)
        # Arbitrary, inconsistent beatnotes: every coefficient must be exact,
        # not only in the cancelling configuration.
        cal=SidebandCalibration(rng.uniform(-.3,.3,30),rng.uniform(.8,1.2,6),rng.uniform(.2,.5,6))
        factor=(rng.standard_normal((11,57,58))+1j*rng.standard_normal((11,57,58)))*1e-20
        csd=factor@factor.conj().transpose(0,2,1)
        for generation in (1,2):
            for channels in (XYZ,AET):
                o=observation(channels)
                t=(o.first_sample_index+np.arange(o.geometry.used_samples))*4.
                h=np.stack([nested(v,t,generation,RATE,cal) for v in self.f])
                if channels==AET:
                    h=np.einsum("ab,ftbc->ftac",BASIS,h)
                h=np.einsum("it,fta->fia",fourier_operator(o),h.reshape(11,-1,57))
                ref=np.einsum("fia,fab,fjb->ij",h,csd,h.conj()).real
                got=run(o,self.f,factor,cal,generation=generation)
                sd=np.sqrt(np.diag(ref));error=np.max(abs(got.covariance-ref)/sd[:,None]/sd)
                self.assertLess(error,3e-12)
                print(f"clock corrected TDI-{generation} {channels}: full-CSD error={error:.3e}")
        for d in range(3,57):
            w=np.zeros((11,57));w[:,d]=1.
            ref=np.einsum("fi,fj->ij",h[:,:,d],h[:,:,d].conj()).real
            peak=np.max(np.diag(ref));actual=run(o,self.f,w,cal).covariance
            if d<6:
                continue  # Retained-laser rounding: covered by test_split_carrier.
            self.assertLess(np.max(abs(actual-ref)),3e-12*max(peak,1e-3),P[d])
        block=run(o,self.f,factor,cal,block=((0,1),(1,2)))
        self.assertTrue(block.matches(got))
        np.testing.assert_array_equal(block.covariance,got.covariance[block.row_slice,block.column_slice])

    def test_clock_cancellation_on_moving_arms(self):
        o=observation(XYZ)
        w=np.zeros((11,57));w[:,36:39]=1.
        def rms(cal,**kw):
            return np.sqrt(np.max(np.diag(run(o,self.f,w,cal,**kw).covariance)))
        ideal=calibration()
        raw=SplitCarrierCalibration(ideal.clock_gains[:18],ideal.optical_ratios)
        uncorrected=np.sqrt(np.max(np.diag(run(o,self.f,w[:,:39],raw,channels=SPLIT_CARRIER_CHANNELS).covariance)))
        for generation in (1,2):
            # Consistent constant beatnotes: exact even for flexing arms.
            self.assertLess(rms(ideal,generation=generation),1e-12*uncorrected)
        # A declared Doppler/clock mismatch leaves a residual linear in it.
        shift=np.array([.5,6.25,-3.75])
        small,large=(rms(calibration(e*RATE/1e-4,e*shift)) for e in (1e-7,1e-6))
        self.assertAlmostEqual(large/small,10.,delta=.01)
        self.assertLess(large,1e-4*uncorrected)
        print(f"clock rms per unit clock: uncorrected={uncorrected:.2e}, ideal={rms(ideal):.2e}, 1e-6 mismatch={large:.2e}")

    def test_drifting_beatnotes_against_nested_equations(self):
        rng=np.random.default_rng(13)
        factor=(rng.standard_normal((11,57,58))+1j*rng.standard_normal((11,57,58)))*1e-20
        csd=factor@factor.conj().transpose(0,2,1)
        o=observation(AET);t=(o.first_sample_index+np.arange(o.geometry.used_samples))*4.
        constant=SidebandCalibration(rng.uniform(-.3,.3,30),rng.uniform(.8,1.2,6),rng.uniform(.2,.5,6))
        seen=set()
        for tracked in (True,False):
            # Exaggerated rates: order-one gain changes over the record.
            cal=replace(constant,drift=BeatnoteDrift(rng.uniform(-.01,.01,30),37.,tracked))
            for generation in (1,2):
                h=np.einsum("ab,ftbc->ftac",BASIS,np.stack([nested(v,t,generation,RATE,cal) for v in self.f]))
                h=np.einsum("it,fta->fia",fourier_operator(o),h.reshape(11,-1,57))
                ref=np.einsum("fia,fab,fjb->ij",h,csd,h.conj()).real
                got=run(o,self.f,factor,cal,generation=generation)
                sd=np.sqrt(np.diag(ref));error=np.max(abs(got.covariance-ref)/sd[:,None]/sd)
                self.assertLess(error,3e-12)
                print(f"drifting beatnotes TDI-{generation} tracked={tracked}: full-CSD error={error:.3e}")
            seen.add(got.response_sha256)
            block=run(o,self.f,factor,cal,block=((1,2),(0,1)))
            np.testing.assert_array_equal(block.covariance,got.covariance[block.row_slice,block.column_slice])
        self.assertEqual(len(seen),2)
        zero=run(o,self.f,factor,replace(constant,drift=BeatnoteDrift((0.,)*30,37.,True)))
        np.testing.assert_array_equal(zero.covariance,run(o,self.f,factor,constant).covariance)

    def test_drift_residual_orders(self):
        """Tracked linear drift cancels in TDI-2 up to arm-length rates."""
        o=observation(XYZ);w=np.zeros((11,57));w[:,36:39]=1.
        base=calibration()
        rates=np.zeros(30);rates[:6]=np.array([1.,-2.,1.5,.7,-1.1,2.2])*1e-6
        rates[6:12]=np.array([.5,-.4,-.5,.8,.4,-.8])*1e-6;rates[12:18]=rates[6:12]
        # Sideband and carrier beatnotes drift together on static arms.
        rates[18:24]=rates[:6];rates[24:30]=rates[6:12]
        equal=TabulatedDelays(np.array([-200.,1000.]),np.full((2,6),8.3),np.zeros((2,6)))
        def rms(tracked,generation,delays,reference=100.,scale=1.):
            cal=replace(base,drift=BeatnoteDrift(scale*rates,reference,tracked))
            c=split_carrier_model(o,delays,self.f,w,calibration=cal,primitive_channels=P,grid_zero_s=0.,
                generation=generation,model_id="drift",spectral_measure_id="clock",**BUDGET).covariance
            return np.sqrt(np.max(np.diag(c)))
        static=table(np.zeros(6))
        first,second=rms(True,1,equal),rms(True,2,equal)
        self.assertGreater(first,1e-6)
        self.assertLess(second,1e-12)
        # Each arm is crossed at delays with equal sums in both TDI-2 beams,
        # so linear drift also cancels for unequal static arms.
        self.assertGreater(rms(True,1,static),1e-6)
        self.assertLess(rms(True,2,static),1e-12)
        # What remains is the drift times the arm-length change rate.
        slow,fast=rms(True,2,table(RATE/10)),rms(True,2,table(RATE))
        self.assertAlmostEqual(fast/slow,10.,delta=.05)
        self.assertLess(abs(rms(True,2,table(RATE),scale=2.)/fast-2),1e-3)
        self.assertLess(fast,1e-2*first)
        # A frozen correction degrades with the age of its beatnotes.
        old,new=rms(False,2,static,reference=-1e6),rms(False,2,static,reference=-1e5)
        self.assertAlmostEqual(old/new,10.,delta=.05)
        self.assertGreater(new,1e3*fast)
        print(f"drift clock residual per unit clock: TDI-1 equal arms={first:.2e}, TDI-2 static={rms(True,2,static):.2e}, "
              f"TDI-2 moving={fast:.2e}, frozen 1e5 s old={new:.2e}")

    def test_invalid_calibration_and_order(self):
        cal=calibration();o=observation(AET);w=np.ones((11,57))
        for bad in ((cal.clock_gains[:18],cal.optical_ratios,cal.modulation_ratios),
                    (cal.clock_gains,cal.optical_ratios,np.zeros(6)),
                    (cal.clock_gains,cal.optical_ratios,())):
            with self.assertRaises(ValueError):SidebandCalibration(*bad)
        for bad in (((0.,)*18,0.,True),((0.,)*30,np.inf,True),((0.,)*30,0.,1)):
            with self.assertRaises(ValueError):BeatnoteDrift(*bad)
        with self.assertRaises(ValueError):replace(cal,drift=(0.,)*30)
        with self.assertRaises(ValueError):run(o,self.f,w,cal,channels=SPLIT_CARRIER_CHANNELS)
        with self.assertRaises(ValueError):run(o,self.f,w[:,:39],cal)


if __name__=="__main__":
    unittest.main()
