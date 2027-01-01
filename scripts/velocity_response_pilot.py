# SPDX-License-Identifier: GPL-3.0-only
"""O(v/c) GW response corrections for loud black-hole binaries, ESA CReMA orbits.

Residual of leading-order TDI-2 A and E when the spacecraft-velocity terms of
van der Steen et al., arXiv:2509.10038v3, are left out. The waveform is the
(2,2) mode of IMRPhenomT from LALSuite: equal masses, aligned spins 0.7,
inclination pi/6, polarization pi/4, as in that paper, but over the last days
only. Noise is the equal-arm SciRD level without Galactic foreground.
"""
import argparse
import json
from pathlib import Path
import time

import lal
import lalsimulation
import numpy as np
from gw_constants import C_M_S, LISA_NOMINAL_ARM_M
from lisa_tdi.broadband import SampledStrain, xyz_strain_response
from lisa_tdi.channel_basis import xyz_to_aet_matrix
from lisa_tdi.equal_arm_noise import symmetric_noise_psd
from lisa_tdi.native_broadband import (NativeGeometry, NativeStrain,
    xyz_strain_response_native, xyz_velocity_correction_native)
from lisa_tdi.plane_wave import PolarizationFrame, _link_geometry, _retarded_terms
from lisa_tdi.sky_map import healpix_directions, polarization_bases
from lisa_tdi.velocity_response import VELOCITY_PARTS, xyz_velocity_correction
from directional_response_pilot import model_from_directory
from moving_arm_laser_pilot import EPOCH, HASHES

CADENCE_S,MARGIN_S = 5.,3000.
BAND_HZ = (1e-4,.02)
MASS,DISTANCE_MPC = 5e6,6800.  # redshifted total mass; luminosity distance near z = 1
SPIN,INCLINATION,PSI = .7,np.pi/6,np.pi/4
DAYS,NSIDE = (30,121),2
ARM_S = LISA_NOMINAL_ARM_M/C_M_S


def waveform(mass):
    """h_plus, h_cross and slopes on a grid with the peak at time zero."""
    start = BAND_HZ[0]*(MASS/mass)**(5/8)  # nearly the same duration for all masses
    m = mass/2*lal.MSUN_SI
    plus,cross = lalsimulation.SimInspiralChooseTDWaveform(m,m,0,0,SPIN,0,0,SPIN,
        DISTANCE_MPC*1e6*lal.PC_SI,INCLINATION,0,0,0,0,CADENCE_S,start,start,None,
        lalsimulation.IMRPhenomT)
    h = np.column_stack((plus.data.data,cross.data.data))
    ramp = round(43200/CADENCE_S)
    h[:ramp] *= (np.sin(np.pi/2*np.arange(ramp)/ramp)**2)[:,None]
    pad = round(MARGIN_S/CADENCE_S)
    h = np.pad(h,((pad,pad),(0,0)))
    slope = np.zeros_like(h)
    for j,w in enumerate((4/5,-1/5,4/105,-1/280),1):
        slope[4:-4] += w*(h[4+j:len(h)-4+j]-h[4-j:len(h)-4-j])/CADENCE_S
    return h,slope,float(plus.epoch)-pad*CADENCE_S


def noise_psd(f):
    """TDI-2 A or E, one-sided fractional frequency, equal arms, SciRD levels."""
    optical = (15e-12)**2*(1+(2e-3/f)**4)*(2*np.pi*f/C_M_S)**2
    mass = (3e-15)**2*(1+(4e-4/f)**2)*(1+(f/8e-3)**4)/(2*np.pi*f*C_M_S)**2
    first = np.array([symmetric_noise_psd(x,ARM_S,s,a).ae for x,s,a in zip(f,optical,mass)])
    return first*4*np.sin(4*np.pi*f*ARM_S)**2


class Source:
    def __init__(self,mass,day):
        self.h,self.slope,start = waveform(mass)
        self.start = start+day*86400.
        self.data = dict(start_s=self.start,cadence_s=CADENCE_S,derivatives=self.slope)
        self.strain = NativeStrain(self.h,**self.data)
        # Interior times: every retarded wavefront stays on the strain grid.
        margin = round(1000/CADENCE_S)
        self.t = self.start+CADENCE_S*np.arange(margin,len(self.h)-margin)
        self.peak = day*86400.
        f = np.fft.rfftfreq(len(self.t),CADENCE_S)
        self.keep = (f >= BAND_HZ[0]) & (f <= BAND_HZ[1])
        self.f = f[self.keep]
        self.scale = CADENCE_S*np.sqrt(4*self.f[1]-4*self.f[0])/np.sqrt(noise_psd(self.f))

    def whiten(self,xyz):
        """Coordinates whose squared norm is the squared A and E SNR."""
        ae = xyz @ xyz_to_aet_matrix().T.real[:,:2]
        return np.fft.rfft(ae,axis=0)[self.keep]*self.scale[:,None]


def polarization(direction):
    u,v = (x[0] for x in polarization_bases(direction[None])[1:3])
    c,s = np.cos(PSI),np.sin(PSI)
    return PolarizationFrame(c*u+s*v,c*v-s*u,-direction)


def checked(response):
    if not response.valid.all():
        raise AssertionError("strain support")
    return response.values


def norm(x):
    return float(np.linalg.norm(x))


def absorbed(source,leading,correction):
    """Phase, delay and SNR left after fitting amplitude, phase and time."""
    f = source.f[:,None]
    basis = np.stack([(leading*x).ravel() for x in (1,1j,-2j*np.pi*f)])
    real = lambda x: np.concatenate((x.real,x.imag),axis=-1)
    a,b = real(basis).T,real(correction.ravel())
    size = np.linalg.norm(a,axis=0)
    fit = np.linalg.lstsq(a/size,b,rcond=None)[0]
    offset = np.vdot(leading,correction)/np.vdot(leading,leading)
    return {"amplitude_only_shift":float(offset.real),"phase_only_shift_rad":float(offset.imag),
        "time_shift_s":float(fit[2]/size[2]),"snr_after_fit":norm(b-a/size@fit)}


def without_jacobians(source,geometry,frame,times):
    """Change of the leading response when delay rates are ignored in the TDI chain."""
    strain = SampledStrain(source.h,**source.data)
    out = np.zeros((len(times),3))
    for i,sign,q,_,tau,jac,link in _retarded_terms(times,geometry,2):
        position,n = _link_geometry(q,geometry,link,tau)
        delta = tau*np.sum((n-frame.k)**2,axis=1)/2
        mean,_ = strain.mean_derivative(q-position@frame.k/C_M_S,delta)
        nu,nv = n@frame.u,n@frame.v
        out[:,i] += sign*(1-jac)*-tau/2*((nu**2-nv**2)*mean[:,0]+2*nu*nv*mean[:,1])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbits",type=Path)
    parser.add_argument("--days",type=int,nargs="+",default=DAYS)
    parser.add_argument("--nside",type=int,default=NSIDE)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    reference = model_from_directory(args.orbits)
    paths = [next(args.orbits.glob(f"*lisa{i}.oem")) for i in (1,2,3)]
    native = NativeGeometry.from_esa_oem(paths,epoch_tcb=EPOCH,expected_sha256=HASHES)
    directions = np.asarray(healpix_directions(args.nside,"RING"))

    def evaluate(source,direction,parts=VELOCITY_PARTS):
        a = dict(geometry=native,frame=polarization(direction),strain=source.strain,generation=2,
                 workers=args.workers)
        return (source.whiten(checked(xyz_strain_response_native(source.t,**a))),
                source.whiten(checked(xyz_velocity_correction_native(source.t,parts=parts,**a))))

    worst,epochs = None,[]
    for day in args.days:
        source = Source(MASS,day)
        rows = []
        for i,direction in enumerate(directions):
            leading,correction = evaluate(source,direction)
            rows.append((norm(leading),norm(correction),absorbed(source,leading,correction)["snr_after_fit"]))
            if worst is None or rows[-1][1] > worst[0]:
                worst = (rows[-1][1],day,i)
        snr,residual,left = np.array(rows).T
        epochs.append({"merger_day":day,"snr_range":[snr.min(),snr.max()],
            "residual_snr":{"median":np.median(residual),"max":residual.max()},
            "residual_over_snr":{"median":np.median(residual/snr),"max":(residual/snr).max()},
            "residual_snr_after_fit":{"median":np.median(left),"max":left.max()}})
        print(json.dumps(epochs[-1]),flush=True)

    _,day,pixel = worst
    direction = directions[pixel]
    source = Source(MASS,day)
    leading,correction = evaluate(source,direction)
    parts = {p:norm(evaluate(source,direction,(p,))[1]) for p in VELOCITY_PARTS}
    # Same direction, other masses.
    masses = []
    for mass in (1e6,MASS,2e7):
        s = Source(mass,day)
        y,dy = evaluate(s,direction)
        masses.append({"redshifted_mass_msun":mass,"snr":norm(y),"residual_snr":norm(dy),
                       **absorbed(s,y,dy)})
    # The last hours carry nearly all the SNR and bound the Python cost.
    frame = polarization(direction)
    near = source.t[abs(source.t-source.peak) < 6000]
    a = dict(frame=frame,generation=2)
    slow = SampledStrain(source.h,**source.data)
    dy = checked(xyz_velocity_correction(near,geometry=reference,strain=slow,**a))
    quick = checked(xyz_velocity_correction_native(near,geometry=native,strain=source.strain,**a))
    y = checked(xyz_strain_response(near,geometry=reference,strain=slow,**a))
    agreement = float(abs(quick-dy).max()/abs(dy).max())
    if not agreement < 1e-7:
        raise AssertionError(f"native and Python corrections differ: {agreement}")
    jacobian = without_jacobians(source,reference,frame,near)
    ratio = max(e["residual_over_snr"]["max"] for e in epochs)
    if not 1e-5 < ratio < 5e-3:
        raise AssertionError(f"unexpected correction size {ratio}")
    report = {"model":"TDI-2 A and E, O(v/c) GW response corrections, IMRPhenomT (2,2), ESA CReMA 2.0",
        "limitations":"last days before merger, equal-arm SciRD noise without foreground, no parameter estimation",
        "versions":{"lalsimulation":lalsimulation.__version__,"numpy":np.__version__},
        "source_sha256":HASHES,"epoch_tcb":EPOCH,"nside":args.nside,"directions":len(directions),
        "source":{"redshifted_mass_msun":MASS,"distance_mpc":DISTANCE_MPC,"spin":SPIN,
            "inclination":INCLINATION,"psi":PSI,"duration_days":len(source.t)*CADENCE_S/86400},
        "epochs":epochs,"largest_residual":{"merger_day":day,"pixel_ring":pixel,"snr":norm(leading),
            "residual_snr":norm(correction),"residual_snr_by_part":parts,**absorbed(source,leading,correction)},
        "masses":masses,"native_python_relative_difference":agreement,
        "near_merger_rms_over_leading":{"velocity":norm(dy)/norm(y),"ignored_delay_jacobians":norm(jacobian)/norm(y)},
        "elapsed_s":time.perf_counter()-started}
    text = json.dumps(report)
    if args.output:
        args.output.write_text(text+"\n")
    print(text)


if __name__ == "__main__":
    main()
