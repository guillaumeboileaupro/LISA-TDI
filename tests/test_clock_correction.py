# SPDX-License-Identifier: GPL-3.0-only
"""Sideband clock correction against nested equations and clock cancellation."""
import os
import unittest

import numpy as np

from lisa_tdi.optical_links import LINKS
from lisa_tdi.spectral_secondary import (SPLIT_CARRIER_CHANNELS,SPLIT_SIDEBAND_CHANNELS as P,
    SidebandCalibration,SplitCarrierCalibration,split_carrier_block,split_carrier_model)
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
    gain=dict(zip(ROWS,cal.clock_gains));ratio=dict(zip(MOSAS,cal.optical_ratios))
    m=dict(zip(MOSAS,cal.modulation_ratios))

    def x(name,t):
        out=np.zeros((len(t),57),complex);out[:,P.index(name)]=np.exp(2j*np.pi*f*t);return out

    def delay(fn,mosa,t):
        l=LINKS.index(mosa[::-1])
        return (1-rate[l])*fn(t-(TAU[l]+rate[l]*t))

    carrier=lambda a,t:x(f"laser_{a}",t)
    sideband=lambda a,t:x(f"laser_{a}",t)+m[a]*(x(f"clock_{a[0]}",t)+x(f"modulation_{a}",t))

    def beat(kind,a,t):
        beam=sideband if kind.endswith("sb") else carrier
        if kind.startswith("sci"):
            y=delay(lambda u:beam(a[::-1],u),a,t)
        else:
            y=beam(adjacent(a),t)+x(f"backlink_{a}",t)
        y=y-beam(a,t)+x(f"oms_{kind}_{a}",t)-gain[f"{kind}_{a}"]*x(f"clock_{a[0]}",t)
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
    def coupling(a):
        b=a[::-1]
        half=lambda c:(gain[f"ref_{c}"]-gain[f"tmi_{c}"])/2
        receiver,sender=-gain[f"sci_{a}"]-half(a),-half(b)
        if a in RETAINED:
            sender-=(gain[f"ref_{b}"]-gain[f"ref_{adjacent(b)}"])/2
        else:
            receiver-=(gain[f"ref_{adjacent(a)}"]-gain[f"ref_{a}"])/2
        return receiver,sender

    def beam(path,t):
        a=f"{path[0]}{path[1]}"
        links=[f"{i}{j}" for i,j in zip(path,path[1:])]
        remaining=coupling(a)[1]+sum(sum(coupling(b)) for b in links[1:])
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

    def test_invalid_calibration_and_order(self):
        cal=calibration();o=observation(AET);w=np.ones((11,57))
        for bad in ((cal.clock_gains[:18],cal.optical_ratios,cal.modulation_ratios),
                    (cal.clock_gains,cal.optical_ratios,np.zeros(6)),
                    (cal.clock_gains,cal.optical_ratios,())):
            with self.assertRaises(ValueError):SidebandCalibration(*bad)
        with self.assertRaises(ValueError):run(o,self.f,w,cal,channels=SPLIT_CARRIER_CHANNELS)
        with self.assertRaises(ValueError):run(o,self.f,w[:,:39],cal)


if __name__=="__main__":
    unittest.main()
