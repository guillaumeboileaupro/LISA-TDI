# SPDX-License-Identifier: GPL-3.0-only
"""ESA CReMA qualification of split SCI/REF/TMI carriers through retarded eta/TDI-2.

The production path is the native LISA-Noise carrier graph compiled into the
retarded spectral kernel. The oracle expands the published measurement and
intermediary equations term by term, with independently evaluated paths.

Levels are illustrative constants stated below, NOT a mission calibration:
beatnotes and correlations are synthetic, calibration is constant in time,
the main comparison leaves clock noise uncorrected. A second budget applies
the SCI/REF sideband correction with Doppler-consistent beatnotes. Ranging,
laser locking and onboard filtering are absent.
"""
import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
from gw_constants import C_M_S
from gw_core.periodogram import Observable
from gw_core.time_varying_fourier import TimeVaryingFourierContract, observe_time_varying_fourier
from lisa_tdi.ephemeris import GeometricDelays, read_esa_oem
from lisa_tdi.native_broadband import NativeGeometry
from lisa_tdi.optical_links import LINKS
from lisa_tdi.retarded import TabulatedDelays
from lisa_tdi.spectral_secondary import (SPLIT_CARRIER_CHANNELS as P,
    SPLIT_SIDEBAND_CHANNELS as PS, BeatnoteDrift, SidebandCalibration, SplitCarrierCalibration,
    split_carrier_block, split_carrier_model)
from finite_secondary_covariance_pilot import (BASIS, BEAMS, CADENCE, DAYS, FIRST, QUADRATURE,
    SAMPLES, direct_fourier, normalized_error, observation as reduced_observation)
from moving_arm_laser_pilot import CARRIER_HZ, EPOCH, HASHES, LASER_ASD_HZ
from moving_arm_secondary_pilot import BAND

BUDGET = dict(max_working_bytes=128_000_000,max_terms=4_000_000_000)
MOSAS = ("12","21","13","31","23","32")
FAMILIES = ("laser","tm","backlink","oms_sci","oms_ref","oms_tmi","clock")
# Illustrative white displacement ASDs in m/sqrt(Hz), test-mass acceleration
# in m/s^2/sqrt(Hz), and clock rate PSD coefficient (1/f) in 1.
DISPLACEMENT = dict(backlink=3e-12,oms_sci=6.35e-12,oms_ref=3.32e-12,oms_tmi=1.42e-12)
ACCELERATION = 2.4e-15
CLOCK_FLICKER = 4e-27
# LISA Instrument 2.3.0 default sideband readout ASDs (m/sqrt(Hz)), modulation
# frequencies (Hz) and modulation noise ASDs, the latter scaling as f^(1/3).
SIDEBAND_DISPLACEMENT = dict(oms_sci_sb=1.25e-11,oms_ref_sb=7.9e-12)
MODULATION_HZ = np.array([2.4,2.401,2.401,2.4,2.4,2.401])*1e9
MODULATION_ASD = np.array([.52,5.2,5.2,.52,.52,5.2])*1e-13
# Synthetic signed beatnotes in Hz; REF and TMI share one offset per MOSA.
SCI_BEATNOTE = np.array([8.1,-9.4,12.3,-17.2,21.6,-14.9])*1e6
REF_BEATNOTE = np.array([11.7,-7.6,-11.7,16.8,7.6,-16.8])*1e6
LOCAL_OFFSET = np.array([0.,9.2,11.7,-14.5,16.8,2.3])*1e6
CALIBRATION = SplitCarrierCalibration(
    tuple(np.concatenate((SCI_BEATNOTE,REF_BEATNOTE,REF_BEATNOTE))/CARRIER_HZ),
    tuple(1+LOCAL_OFFSET/CARRIER_HZ))
SHARE = np.linspace(.05,.55,39)
PHASE_DELAY = np.linspace(-7.5,7.5,39)
THIRD = lambda i,j: 6-i-j


def quadrature(count,band=BAND):
    df = (band[1]-band[0])/count
    f = band[0]+(np.arange(count)+.5)*df
    psd = dict(laser=np.full(count,(LASER_ASD_HZ/CARRIER_HZ)**2),
               tm=(ACCELERATION/(2*np.pi*f*C_M_S))**2,clock=CLOCK_FLICKER/f)
    psd |= {k:(2*np.pi*f*v/C_M_S)**2 for k,v in DISPLACEMENT.items()}
    return f,df*np.stack([psd[name.rsplit("_",1)[0]] for name in P],axis=1)


def sideband_weights(f,weights):
    """Append modulation and sideband readout to the 39 carrier variances."""
    df = f[1]-f[0]
    modulation = df*(MODULATION_ASD*f[:,None]**(1/3))**2
    readout = [np.repeat(df*(2*np.pi*f*v/C_M_S)[:,None]**2,6,axis=1) for v in SIDEBAND_DISPLACEMENT.values()]
    return np.concatenate((weights,modulation,*readout),axis=1)


def drift_budget(o,tab,f,weights,times,options,perfect,gains,m):
    """Clock residual when beatnotes drift with the orbital Doppler rate.

    Free-running lasers: SCI beatnotes follow minus the light-time rate, so
    their drift is minus its derivative; REF and TMI stay constant. A lock
    or frequency plan would redistribute and possibly increase this drift.
    The frozen case extrapolates it linearly from beatnotes measured earlier.
    """
    span = 600.
    if tab.times_s[-1]-tab.times_s[0] < span:
        span = tab.times_s[-1]-tab.times_s[0]
    ends = np.array([tab.times_s[0],tab.times_s[0]+span])
    change = np.array([np.diff(tab.at(x[::-1],ends)[1])[0]/span for x in MOSAS])
    reverse = [MOSAS.index(x[::-1]) for x in MOSAS]
    local = np.array(CALIBRATION.optical_ratios)
    rates = np.zeros(30)
    rates[:6] = -change*local[reverse]
    rates[18:24] = -change*(local[reverse]+m[reverse])
    clock = sideband_weights(f,weights)*np.char.startswith(np.array(PS),"clock")

    def ratio(age,tracked):
        cal = SidebandCalibration(gains,CALIBRATION.optical_ratios,m,
            drift=BeatnoteDrift(rates,float(times[0]-age),tracked))
        c = np.diag(split_carrier_model(o,tab,f,clock,**(options|dict(calibration=cal))).covariance)/perfect
        return {ch:float(np.max(c[[x[1]==ch for x in o.row_labels]])) for ch in o.channels}
    ages = {"1_hour":3600.,"1_day":86400.,"10_days":864000.}
    tracked = {k:ratio(v,True) for k,v in ages.items()}
    assert max(max(v.values()) for v in tracked.values()) < 1e-6
    return dict(max_abs_gain_rate_per_s=float(np.max(abs(rates))),
        max_abs_beatnote_drift_hz_per_s=float(np.max(abs(rates))*CARRIER_HZ),
        tracked_clock_residual=tracked,frozen_clock_residual={k:ratio(v,False) for k,v in ages.items()})


def clock_corrected_budget(o,tab,f,weights,times,fractions):
    """Diagonal noise relative to the same instrument with perfect clocks.

    Sideband beatnotes use the Doppler rates of the first reception sample,
    then stay constant, so the correction is tested with the actual
    (1-d) m_remote mismatch instead of an ideal m_remote.
    """
    m = MODULATION_HZ/CARRIER_HZ
    rates = np.array([tab.at(MOSAS[i][::-1],times[:1])[1][0] for i in range(6)])
    reverse = [MOSAS.index(x[::-1]) for x in MOSAS]
    adjacent = [MOSAS.index(f"{x[0]}{THIRD(int(x[0]),int(x[1]))}") for x in MOSAS]
    gains = np.concatenate((CALIBRATION.clock_gains,
        np.array(CALIBRATION.clock_gains[:6])+(1-rates)*m[reverse]-m,
        np.array(CALIBRATION.clock_gains[6:12])+m[adjacent]-m))
    options = dict(primitive_channels=PS,grid_zero_s=0.,generation=2,model_id="CReMA clock corrected eta",
        spectral_measure_id="illustrative sideband levels",
        calibration=SidebandCalibration(gains,CALIBRATION.optical_ratios,m),**BUDGET)
    full = sideband_weights(f,weights)
    labels = np.array([name.rsplit("_",1)[0] for name in PS])

    def diagonal(mask):
        return np.diag(split_carrier_model(o,tab,f,full*mask,**options).covariance)
    # Perfect clocks: no clock, modulation or sideband readout noise at all.
    perfect = diagonal(~np.isin(labels,("clock","modulation","oms_sci_sb","oms_ref_sb")))
    ratio = {}
    for name,group in (("clock_residual",("clock",)),("modulation",("modulation",)),
                       ("sideband_readout",("oms_sci_sb","oms_ref_sb"))):
        r = diagonal(np.isin(labels,group))/perfect
        ratio[name] = {ch:float(np.max(r[[x[1]==ch for x in o.row_labels]])) for ch in o.channels}
    # Differencing sidebands feeds carrier readout back at the level of the
    # beatnote over modulation frequency, about one percent.
    raw = split_carrier_model(o,tab,f,weights*(np.array([n.rsplit("_",1)[0] for n in P])!="clock"),
        calibration=CALIBRATION,primitive_channels=P,grid_zero_s=0.,generation=2,
        model_id="CReMA perfect clock eta",spectral_measure_id="illustrative",**BUDGET)
    unchanged = float(np.max(abs(perfect/np.diag(raw.covariance)-1)))
    assert max(ratio["clock_residual"].values()) < 1e-6
    assert unchanged < .05 and max(ratio["modulation"].values()) < .2
    uncorrected = {ch:v/(1-v) for ch,v in fractions["clock"].items()}
    return dict(relative_to="same noise without clock terms, diagonal maxima",
        before_correction=dict(clock=uncorrected),after_correction=ratio,
        drift=drift_budget(o,tab,f,weights,times,options,perfect,gains,m),
        other_noise_relative_change=unchanged,max_abs_doppler_rate=float(np.max(abs(rates))))


def observation(day):
    o = reduced_observation(day)
    return TimeVaryingFourierContract(o.geometry,o.channels,Observable.FRACTIONAL_FREQUENCY,
        tuple(f"{c}-FF-split-carrier" for c in o.channels),o.time_grid_id,FIRST,"zero-mean Gaussian split-carrier fixture")


def measurement(kind,i,j):
    """Literal local carrier equations, as (primitive, coefficient); the
    distant laser of SCI is returned separately under the key 'remote'."""
    m = f"{i}{j}"
    row = ("sci","ref","tmi").index(kind)*6+MOSAS.index(m)
    out = [(f"laser_{m}",-1.),(f"oms_{kind}_{m}",1.),(f"clock_{i}",-CALIBRATION.clock_gains[row])]
    if kind != "sci":
        out += [(f"laser_{i}{THIRD(i,j)}",1.),(f"backlink_{m}",1.)]
    if kind == "tmi":
        out += [(f"tm_{m}",-2*CALIBRATION.optical_ratios[MOSAS.index(m)])]
    return out


def expand_eta(i,j):
    """Uncombined (delayed?, primitive, coefficient) terms of eta_ij."""
    here = [("sci",i,j,1.),("ref",i,j,.5),("tmi",i,j,-.5)]
    there = [("ref",j,i,.5),("tmi",j,i,-.5)]
    k = THIRD(i,j)
    if (i,j) in ((1,2),(2,3),(3,1)):
        there += [("ref",j,i,.5),("ref",j,k,-.5)]
    else:
        here += [("ref",i,k,.5),("ref",i,j,-.5)]
    out = [(True,f"laser_{j}{i}",1.)]
    for delayed,group in ((False,here),(True,there)):
        for kind,a,b,scale in group:
            out += [(delayed,name,scale*c) for name,c in measurement(kind,a,b)]
    return out


def path_terms(model,times,epoch):
    """[(XYZ row, accumulated delay, signed Jacobian, {primitive: coefficient list})]."""
    out = []
    for row,(p,n) in enumerate(BEAMS):
        for sign,beam in ((1.,p+n),(-1.,n+p)):
            delay,jac = np.zeros(len(times)),np.ones(len(times))
            for link in beam:
                sender,receiver = map(int,LINKS[link])
                tau,rate = model.at(LINKS[link],epoch+times-delay)
                after,after_jac = delay+tau,jac*(1-rate)
                terms = expand_eta(receiver,sender)
                out.append((row,delay,sign*jac,[t[1:] for t in terms if not t[0]]))
                out.append((row,after,sign*after_jac,[t[1:] for t in terms if t[0]]))
                delay,jac = after,after_jac
    return out


def projected_modes(f,times,terms,a):
    x = np.zeros((len(f),SAMPLES,3,39),complex)
    for row,delay,weight,local in terms:
        phase = weight*np.exp(2j*np.pi*f[:,None]*(times-delay))
        for name,c in local:
            x[:,:,row,P.index(name)] += c*phase
    x = np.einsum("ab,ftbc->ftac",BASIS,x).reshape(len(f),-1,39)
    return np.einsum("it,fta->fia",a,x)


def oracle(f,weights,times,terms,a):
    """Independent covariance, correlated covariance and its conjugated control."""
    ind,cor,wrong = (np.zeros((len(a),len(a))) for _ in range(3))
    diag = np.arange(39)
    for k in range(0,len(f),128):
        sl = slice(k,k+128)
        h = projected_modes(f[sl],times,terms,a)
        ind += np.einsum("fia,fa,fja->ij",h,weights[sl],h.conj(),optimize=True).real
        cross = np.sqrt(weights[sl,:,None]*weights[sl,None,:]*SHARE[:,None]*SHARE)
        cross = cross*np.exp(2j*np.pi*f[sl,None,None]*(PHASE_DELAY[:,None]-PHASE_DELAY))
        cross[:,diag,diag] = weights[sl]
        cor += np.einsum("fia,fja->ij",h@cross,h.conj(),optimize=True).real
        wrong += np.einsum("fia,fja->ij",h@cross.conj(),h.conj(),optimize=True).real
    return ind,cor,wrong


def epoch(day,direct,native,f,weights,coarse):
    t0 = day*86400.
    times = (FIRST+np.arange(SAMPLES))*CADENCE
    grid = np.arange(-100.,times[-1]+40.,10.)
    raw = native.tabulate(t0+grid)
    tab = TabulatedDelays(grid,raw.light_times_s,raw.light_time_rates)
    o = observation(day)
    a = direct_fourier(o)
    ref,ref_cor,wrong = oracle(f,weights,times,path_terms(tab,times,0.),a)
    geometric = oracle(f,weights,times,path_terms(direct,times,t0),a)[0]
    options = dict(calibration=CALIBRATION,primitive_channels=P,grid_zero_s=0.,generation=2,
        model_id="CReMA split carrier eta",spectral_measure_id="illustrative split levels",**BUDGET)

    def model(nodes,measure):
        return split_carrier_model(o,tab,nodes,measure,**options)
    started = time.perf_counter()
    got = model(f,weights)
    seconds = time.perf_counter()-started
    error = normalized_error(got.covariance,ref)
    geometry_error = normalized_error(got.covariance,geometric)
    quad_error = normalized_error(model(*coarse).covariance,got.covariance)
    assert error < 5e-10 and geometry_error < 2e-7 and quad_error < 1e-4
    # Same auto powers, one coherent complex mode across all 39 primitives.
    labels = np.array([name.rsplit("_",1)[0] for name in P])

    def correlated(w):
        shared = np.sqrt(w*SHARE)*np.exp(2j*np.pi*f[:,None]*PHASE_DELAY)
        return model(f,w*(1-SHARE)).covariance+model(f,shared[:,:,None]).covariance
    # Laser phases cancel to about 1e-14 of the laser amplitude in binary64.
    # Correlation with weak drivers makes that rounding enter linearly, in
    # kernel and oracle alike; without lasers the comparison stays strict.
    laser_free = weights*(labels!="laser")
    free_error = normalized_error(correlated(laser_free),oracle(f,laser_free,times,path_terms(tab,times,0.),a)[1])
    cor_error,control = normalized_error(correlated(weights),ref_cor),normalized_error(wrong,ref_cor)
    assert free_error < 5e-12 and cor_error < 5e-9 and control > 1e-3
    tiles = np.empty_like(got.covariance)
    for left in ((0,1),(1,2)):
        for right in ((0,1),(1,2)):
            b = split_carrier_block(o,tab,f,weights,left=left,right=right,**options)
            assert b.matches(got)
            tiles[b.row_slice,b.column_slice] = b.covariance
    np.testing.assert_array_equal(tiles,got.covariance)
    sd = np.sqrt(np.diag(ref))
    corr = ref/sd[:,None]/sd
    z = np.linalg.cholesky(corr)@np.random.default_rng(20261230+day).standard_normal(len(sd))
    # Any real observation of matching contract is a valid likelihood input.
    samples = np.linalg.lstsq(a,z*sd,rcond=None)[0].reshape(SAMPLES,3)
    measured = observe_time_varying_fourier(samples,o,**BUDGET)
    zz = measured.coefficients/sd
    ref_nll = .5*(len(zz)*np.log(2*np.pi)+2*np.log(sd).sum()+np.linalg.slogdet(corr)[1]
                  +zz@np.linalg.solve(corr,zz))
    nll_error = abs(got.nll(measured,**BUDGET)-ref_nll)
    assert nll_error < 1e-7
    # Fraction of the diagonal contributed by every family; also closes
    # additivity, so a missing family cannot be absorbed by a dominant one.
    total = np.zeros_like(ref)
    fractions = {}
    for family in FAMILIES:
        c = model(f,weights*(labels==family)).covariance
        total += c
        ratio = np.diag(c)/np.diag(ref)
        fractions[family] = {ch:float(np.max(ratio[[r[1]==ch for r in o.row_labels]])) for ch in o.channels}
    additivity = normalized_error(total,got.covariance)
    assert additivity < 5e-12
    # Zero with matched geometry in exact arithmetic up to TDI-2 flexing.
    assert max(fractions["laser"].values()) < 1e-3
    return dict(day=day,full_band_covariance_error=error,direct_geometry_covariance_error=geometry_error,
        correlated_covariance_error=cor_error,
        correlated_laser_free_covariance_error=free_error,conjugated_csd_control_error=control,
        quadrature_error=quad_error,family_additivity_error=additivity,nll_error=float(nll_error),
        block_reconstruction_error=0.,correlation_condition=float(np.linalg.cond(corr)),
        max_diagonal_fraction_by_family=fractions,
        clock_correction=clock_corrected_budget(o,tab,f,weights,times,fractions),compute_s=seconds)


def run(directory):
    started = time.perf_counter()
    paths = [directory/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j+1}.oem" for j in range(3)]
    direct = GeometricDelays(tuple(read_esa_oem(p,epoch_tcb=EPOCH,expected_sha256=d)
                                  for p,d in zip(paths,HASHES)))
    native = NativeGeometry.from_esa_oem(paths,epoch_tcb=EPOCH,expected_sha256=HASHES)
    f,weights = quadrature(QUADRATURE)
    coarse = quadrature(QUADRATURE//2)
    epochs = [epoch(day,direct,native,f,weights,coarse) for day in DAYS]
    return dict(model="split SCI/REF/TMI carriers, eta, TDI-2 AET, ESA CReMA 2.0",
        limitations="illustrative levels, synthetic beatnotes (constant, or linear in time in the drift budget) and correlations, perfect ranging, no locking or filtering",
        band_hz=list(BAND),quadrature_midpoints=QUADRATURE,laser_asd_hz=LASER_ASD_HZ,
        displacement_asd_m=DISPLACEMENT,acceleration_asd=ACCELERATION,clock_flicker=CLOCK_FLICKER,
        epochs=epochs,elapsed_s=time.perf_counter()-started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    print(json.dumps(run(parser.parse_args().orbit_directory),indent=2,allow_nan=False))
