# SPDX-License-Identifier: GPL-3.0-only
"""Bounded ESA CReMA moving-geometry secondary-noise covariance qualification.

Native geometry, LISA-Noise driver spectra, composed TDI response and
GW-Core/Rust covariance. The NumPy code is an independent small dense and
continuous-frequency quadrature oracle, not the production covariance path.
The input levels are the illustrative unequal Hartwig-model ASDs, not
in-flight noise measurements. Correlated primitive modes are controlled
synthetic fixtures preserving those auto spectra. No laser, clock or sky model.
"""
import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
from gw_core.contracts import FrequencyAxis, SampleAxis
from gw_core.periodogram import Observable
from gw_core.spectral_provenance import EmpiricalSampling
from gw_core.stationary_fourier import FourierGeometry
from gw_core.time_varying_fourier import (TimeVaryingFourierContract, apply_sampled_response,
    observe_time_varying_fourier, time_varying_fourier_model)
from lisa_noise.directed_secondary import DirectedSecondaryNoise
from lisa_tdi.compiled_response import compile_secondary_response, SECONDARY_CHANNELS
from lisa_tdi.spectral_secondary import (spectral_secondary_model,spectral_secondary_covariance_block,
    spectral_secondary_factor_model,spectral_secondary_factor_block)
from lisa_tdi.ephemeris import GeometricDelays, read_esa_oem
from lisa_tdi.native_broadband import NativeGeometry
from lisa_tdi.optical_links import LINKS
from lisa_tdi.retarded import TabulatedDelays
from moving_arm_laser_pilot import EPOCH, HASHES
from moving_arm_secondary_pilot import BAND, levels

# Explicit pilot choices, not physical constants. Put the upper model cutoff
# at Nyquist to avoid a numerically singular finite latent lag model.
FS = 2*BAND[1]
CADENCE = 1/FS
DAYS = (0, 91, 182, 273)
SAMPLES = 16
FIRST = 20
BINS = (1, 3)
BASIS = np.array([[2.,-1.,-1.],[0.,-1.,1.],[1.,1.,1.]])/np.sqrt([6.,2.,3.])[:,None]
BEAMS = (((3,2,1,0),(1,0,3,2)), ((0,1,5,4),(5,4,0,1)), ((4,5,2,3),(2,3,4,5)))
REVERSE = [1,0,3,2,5,4]
BUDGET = dict(max_working_bytes=64_000_000,max_terms=250_000_000)
PLAN_BUDGET = dict(max_working_bytes=32_000_000,max_tap_terms=1_000_000)
QUADRATURE = 4096


def observation(day):
    geom = FourierGeometry(EmpiricalSampling(SampleAxis(FS,SAMPLES),8,4,3,0,"hann",True),BINS)
    return TimeVaryingFourierContract(geom,("A","E","T"),Observable.FRACTIONAL_FREQUENCY,
            ("A-FF-reduced-secondary","E-FF-reduced-secondary","T-FF-reduced-secondary"),
            f"ESA-CReMA-TCB-{EPOCH}+{day}d",FIRST,"zero-mean Gaussian secondary fixture")


def primitive_quadrature(count):
    df = (BAND[1]-BAND[0])/count
    f = BAND[0]+(np.arange(count)+.5)*df
    physical = DirectedSecondaryNoise(levels())
    axis = FrequencyAxis(tuple(f))
    tm,oms = physical.driver_psds(axis,low_cut_hz=BAND[0],high_cut_hz=BAND[1],
                                  backend="rust",workers=4)
    tm_ref,oms_ref = physical.driver_psds(axis,low_cut_hz=BAND[0],high_cut_hz=BAND[1],
                                          backend="python")
    native = np.column_stack((oms,tm))
    ref = np.column_stack((oms_ref,tm_ref))
    np.testing.assert_allclose(native,ref,rtol=2e-14,atol=0.)
    # One-sided PSD integral, units (fractional frequency)^2. Each
    # positive-frequency midpoint contributes its physical df, not fs/NFFT.
    return f, df*native


def lag_diagonal(f, weights, length):
    return np.cos(2*np.pi*CADENCE*np.arange(length)[:,None]*f)@weights


def full_lags(diagonal):
    length, channels = diagonal.shape
    lag = np.zeros((length,channels,channels))
    lag[:,np.arange(channels),np.arange(channels)] = diagonal
    return lag


def dense_lags(diagonal):
    length,channels = diagonal.shape
    delta = abs(np.arange(length)[:,None]-np.arange(length))
    r = np.zeros((length,channels,length,channels))
    for a in range(channels):
        r[:,a,:,a] = diagonal[delta,a]
    return r.reshape(length*channels,length*channels)


def explicit_terms(model, times, epoch):
    """Independent explicit TDI-2 paths, with noncommuting differentiated delays.

    Terms are (XYZ row, primitive driver, accumulated delay, signed Jacobian).
    Stable relative offsets are used even for late mission epochs.
    """
    terms = []
    for row,(p,n) in enumerate(BEAMS):
        for sign,beam in ((1.,p+n),(-1.,n+p)):
            delay,jac = np.zeros(len(times)),np.ones(len(times))
            for link in beam:
                tau,rate = model.at(LINKS[link],epoch+times-delay)
                next_delay,next_jac = delay+tau,jac*(1-rate)
                terms.extend(((row,link,delay,sign*jac),(row,6+link,delay,sign*jac),
                              (row,6+REVERSE[link],next_delay,sign*next_jac)))
                delay,jac = next_delay,next_jac
    return terms


def reference_sampled_operator(plan, terms):
    """Direct Lagrange product basis, not the Rust barycentric stencil."""
    c = plan.contract
    length = c.latent_samples
    degree = plan.interpolation_degree
    op = np.zeros((SAMPLES,3,length,12))
    for row,a,delay,weight in terms:
        for t in range(SAMPLES):
            q = -delay[t]/CADENCE
            if q == round(q):
                nodes = np.array([int(round(q))])
                coeff = np.ones(1)
            else:
                start = int(np.floor(q))-degree//2
                nodes = np.arange(start,start+degree+1)
                coeff = np.array([np.prod((q-nodes[nodes!=j])/(j-nodes[nodes!=j])) for j in nodes])
            idx = t+plan.prehistory_samples+nodes
            if np.any(idx<0) or np.any(idx>=length):
                raise AssertionError("independent stencil outside declared support")
            op[t,row,idx,a] += weight[t]*coeff
    return np.einsum("ab,tbkl->takl",BASIS,op).reshape(SAMPLES*3,length*12)


def direct_fourier(o):
    n = o.geometry.sampling.segment_samples
    w = .5-.5*np.cos(2*np.pi*np.arange(n)/n)
    w /= np.linalg.norm(w)
    rows = []
    for segment,ch,k,part in o.row_labels:
        v = w*np.exp(-2j*np.pi*k*np.arange(n)/n)
        v = v.real if part=="real" else v.imag
        a = np.zeros((o.geometry.used_samples,3))
        start = segment*(n-o.geometry.sampling.overlap_samples)
        a[start:start+n,o.channels.index(ch)] = v-v.mean()
        rows.append(a.ravel())
    return np.asarray(rows)


def exact_harmonics(f, times, terms):
    """Complex gain including physical time phase, in (frequency,time,AET,driver)."""
    x = np.zeros((len(f),SAMPLES,3,12),dtype=complex)
    for row,a,delay,weight in terms:
        x[:,:,row,a] += weight*np.exp(2j*np.pi*f[:,None]*(times-delay))
    return np.einsum("ab,ftbc->ftac",BASIS,x)


def continuous_covariance(f, weights, times, terms, a):
    """Independent direct continuous-frequency covariance, no interpolation."""
    cov = np.zeros((len(a),len(a)))
    for k in range(0,len(f),128):
        sl = slice(k,k+128)
        h = exact_harmonics(f[sl],times,terms).reshape(-1,SAMPLES*3,12)
        projected = np.einsum("it,fta->fia",a,h)*np.sqrt(weights[sl,None,:])
        cov += np.einsum("fia,fja->ij",projected,projected.conj()).real
    return cov


def normalized_error(a,b):
    sd = np.sqrt(np.diag(b))
    return float(np.max(abs(a-b)/sd[:,None]/sd[None,:]))


def controlled_factors(f,weights):
    """Synthetic cross-driver coherence; not a calibrated LISA correlation model.

    Each driver retains its independently calibrated illustrative auto power.
    A frequency-dependent complex shared column mixes OMS and TM; the other
    columns are independent residuals. Every factor is dimensionally an
    integrated fractional-frequency amplitude.
    """
    share=np.linspace(.05,.55,12)
    delay=np.linspace(-7.5,7.5,12)
    factors=np.zeros((len(f),12,13),complex)
    index=np.arange(12)
    factors[:,index,index]=np.sqrt(weights*(1-share))
    factors[:,:,12]=np.sqrt(weights*share)*np.exp(2j*np.pi*f[:,None]*delay)
    return factors


def correlated_continuum_covariance(f,weights,times,terms,a):
    """Independent full CSD contraction; no use of the native factor or H B.

    Construct the signed cross-spectrum analytically from differences in
    phase delays. Explicit diagonal autos are the original physical powers.
    """
    share=np.linspace(.05,.55,12)
    offset=np.linspace(-7.5,7.5,12)
    cov=np.zeros((len(a),len(a)))
    conjugated=np.zeros_like(cov)
    index=np.arange(12)
    for k in range(0,len(f),128):
        sl=slice(k,k+128)
        h=exact_harmonics(f[sl],times,terms).reshape(-1,SAMPLES*3,12)
        h=np.einsum("it,fta->fia",a,h)
        cross=np.sqrt(weights[sl,:,None]*weights[sl,None,:])*np.sqrt(share[:,None]*share[None,:])
        cross=cross*np.exp(2j*np.pi*f[sl,None,None]*(offset[:,None]-offset[None,:]))
        cross[:,index,index]=weights[sl]
        cov+=np.einsum("fia,fja->ij",h@cross,h.conj()).real
        conjugated+=np.einsum("fia,fja->ij",h@cross.conj(),h.conj()).real
    return cov,conjugated


def correlated_qualification(o,tab,f,weights,coarse_f,coarse_weights,times,direct_terms,a,measured):
    factors=controlled_factors(f,weights)
    budget=dict(max_working_bytes=64_000_000,max_terms=1_000_000_000)
    options=dict(primitive_channels=SECONDARY_CHANNELS,grid_zero_s=0.,generation=2,
        model_id="CReMA correlated reduced OMS/TM",
        spectral_measure_id="controlled shared complex mode; illustrative physical autos",**budget)
    def model(nodes,fac):
        return spectral_secondary_factor_model(o,tab,nodes,fac,**options)
    started=time.perf_counter()
    actual=model(f,factors)
    seconds=time.perf_counter()-started
    reference,wrong=correlated_continuum_covariance(f,weights,times,direct_terms,a)
    error=normalized_error(actual.covariance,reference)
    assert error<5e-10
    sign_control=normalized_error(wrong,reference)
    assert sign_control>1e-3
    auto_error=float(np.max(abs(np.sum(abs(factors)**2,axis=2)/weights-1)))
    assert auto_error<3e-15
    coarse=model(coarse_f,controlled_factors(coarse_f,coarse_weights))
    quad_error=normalized_error(coarse.covariance,actual.covariance)
    assert quad_error<1e-4
    ranges=((0,1),(1,2))
    tile_options=options|dict(max_working_bytes=40_000_000)
    reconstructed=np.empty_like(actual.covariance)
    started=time.perf_counter()
    for i,left in enumerate(ranges):
        for right in ranges[i:]:
            b=spectral_secondary_factor_block(o,tab,f,factors,left=left,right=right,**tile_options)
            assert b.matches(actual)
            reconstructed[b.row_slice,b.column_slice]=b.covariance
            reconstructed[b.column_slice,b.row_slice]=b.covariance.T
    block_seconds=time.perf_counter()-started
    np.testing.assert_array_equal(reconstructed,actual.covariance)
    # Independent residual component + coherent component are additive,
    # including correlations between OMS and TM in the coherent component.
    share=np.linspace(.05,.55,12)
    residual=spectral_secondary_model(o,tab,f,weights*(1-share),grid_zero_s=0.,generation=2,
        model_id="CReMA residual",spectral_measure_id="independent residual auto powers",**BUDGET)
    shared=model(f,factors[:,:,12:])
    component_error=normalized_error(residual.covariance+shared.covariance,actual.covariance)
    assert component_error<5e-12
    sd=np.sqrt(np.diag(reference))
    z=measured.coefficients/sd
    norm=reference/sd[:,None]/sd[None,:]
    ref_nll=.5*(len(z)*np.log(2*np.pi)+2*np.log(sd).sum()+np.linalg.slogdet(norm)[1]
                +z@np.linalg.solve(norm,z))
    nll_error=abs(actual.nll(measured,**budget)-ref_nll)
    assert nll_error<1e-7
    # Compare exactly the same low and upper bands as the independent
    # qualification. No extrapolation beyond the admitted 1..80 mHz model.
    band_errors={}
    for label,mask in (("low",f<=.016),("upper",f>=.064)):
        ref,_=correlated_continuum_covariance(f[mask],weights[mask],times,direct_terms,a)
        got=model(f[mask],factors[mask]).covariance
        err=normalized_error(got,ref)
        assert err<5e-9
        band_errors[label]=err
    return dict(full_band_covariance_error=error,quadrature_error=quad_error,
        conjugated_csd_control_error=sign_control,auto_power_error=auto_error,
        component_additivity_error=component_error,nll_error=float(nll_error),
        compute_s=seconds,block_compute_s=block_seconds,block_reconstruction_error=0.,
        band_errors=band_errors,factor_columns=factors.shape[2],factor_input_bytes=factors.nbytes,
        numeric_budget_bytes=budget["max_working_bytes"],
        block_numeric_budget_bytes=tile_options["max_working_bytes"])


def covariance_for_epoch(day, direct, native, f, weights, coarse_f, coarse_weights):
    t0 = day*86400.  # TCB local-coordinate day, exact unit conversion.
    times = (FIRST+np.arange(SAMPLES))*CADENCE
    grid = np.arange(-100.,times[-1]+40.,10.)
    raw = native.tabulate(t0+grid)
    tab = TabulatedDelays(grid,raw.light_times_s,raw.light_time_rates)
    direct_terms = explicit_terms(direct,times,t0)
    tab_terms = explicit_terms(tab,times,0.)
    delay_error = max(np.max(abs(x[2]-y[2])) for x,y in zip(direct_terms,tab_terms))
    jac_error = max(np.max(abs(x[3]-y[3])) for x,y in zip(direct_terms,tab_terms))
    # Bounds are on complete composed paths, not just individual link knots.
    assert delay_error < 2e-8 and jac_error < 2e-10
    o = observation(day)
    a = direct_fourier(o)
    continuous = continuous_covariance(f,weights,times,direct_terms,a)
    tab_continuous = continuous_covariance(f,weights,times,tab_terms,a)
    quadrature = continuous_covariance(coarse_f,coarse_weights,times,direct_terms,a)
    quad_error = normalized_error(quadrature,continuous)
    geom_error = normalized_error(tab_continuous,continuous)
    assert quad_error < 1e-4 and geom_error < 2e-7
    probe = np.array([.001,.003,.008,.016])
    exact = exact_harmonics(probe,times,direct_terms)
    metrics = []
    for degree in (15,31):
        started = time.perf_counter()
        plan = compile_secondary_response(o,tab,grid_zero_s=0.,generation=2,degree=degree,
                    latent_stationary_assumption_id="independent OMS and TM; bounded Hartwig PSD",
                    **PLAN_BUDGET)
        c = plan.contract
        assert c.latent_channels==SECONDARY_CHANNELS
        diagonal = lag_diagonal(f,weights,c.latent_samples)
        lag = full_lags(diagonal)
        model = time_varying_fourier_model(lag,plan.values,c,model_id="CReMA primitive secondary covariance",**BUDGET)
        elapsed = time.perf_counter()-started
        op = reference_sampled_operator(plan,tab_terms)
        b = a@op
        latent_cov = dense_lags(diagonal)
        expected = b@latent_cov@b.T
        cov_error = normalized_error(model.covariance,expected)
        assert cov_error < 5e-11
        # The independent dense Gaussian draw is used only for the NLL
        # oracle, not as the production primitive generator.
        scale = np.sqrt(np.diag(latent_cov))
        norm = latent_cov/scale[:,None]/scale[None,:]
        x = (np.linalg.cholesky(norm)@np.random.default_rng(20261229+day).standard_normal(len(scale)))*scale
        y = apply_sampled_response(x.reshape(c.latent_shape),plan.values,c,**BUDGET)
        measured = observe_time_varying_fourier(y,o,**BUDGET)
        sd = np.sqrt(np.diag(expected))
        z = b@x/sd
        correlation = expected/sd[:,None]/sd[None,:]
        np.testing.assert_allclose(measured.coefficients/sd,z,atol=5e-11,rtol=5e-11)
        ref_nll = .5*(len(z)*np.log(2*np.pi)+2*np.log(sd).sum()+np.linalg.slogdet(correlation)[1]
                     +z@np.linalg.solve(correlation,z))
        nll_error = abs(measured.nll(model,**BUDGET)-ref_nll)
        assert nll_error < 1e-7
        # Near-null transfer errors are absolute and scaled by the peak
        # amplitude of each channel, not divided by exact transfer zeros.
        tlatent = (c.latent_first_sample_index+np.arange(c.latent_samples))*CADENCE
        harmonic = np.exp(2j*np.pi*probe[:,None]*tlatent)
        sampled = np.einsum("toqa,fq->ftoa",op.reshape(SAMPLES,3,c.latent_samples,12),harmonic)
        channel_error = np.max(abs(sampled-exact),axis=(0,1,3))
        channel_peak = np.max(abs(exact),axis=(0,1,3))
        assert np.max(channel_error) < 1e-7
        # Science-band covariance of the same modes, evaluated directly.
        # Do not feed a narrowly band-limited, oversampled and ill-conditioned
        # latent Toeplitz matrix to the strict positive-definite solver.
        # Compare the physical discrete and continuous response on exactly
        # the same weighted modes instead, without a diagonal jitter.
        low = f<=probe[-1]
        low_f,low_weights = f[low],weights[low]
        low_cont = continuous_covariance(low_f,low_weights,times,direct_terms,a)
        low_phasors = np.exp(2j*np.pi*low_f[:,None]*tlatent)
        low_response = np.einsum("toqa,fq->ftoa",op.reshape(SAMPLES,3,c.latent_samples,12),low_phasors)
        low_projected = np.einsum("it,fta->fia",a,low_response.reshape(-1,SAMPLES*3,12))*np.sqrt(low_weights[:,None,:])
        low_disc = np.einsum("fia,fja->ij",low_projected,low_projected.conj()).real
        low_cov_error = normalized_error(low_disc,low_cont)
        assert low_cov_error < 2e-6
        # Full-band continuous difference is not a native solver error.
        # Near Nyquist, centered finite interpolation may be inaccurate.
        diff = normalized_error(model.covariance,continuous)
        diag_ratio = np.diag(model.covariance)/np.diag(continuous)
        by_channel = {ch:float(np.max(abs(diag_ratio[np.array([r[1]==ch for r in o.row_labels])]-1)))
                      for ch in o.channels}
        metrics.append(dict(degree=degree,prehistory=plan.prehistory_samples,
            lookahead=c.lookahead_samples,latent_samples=c.latent_samples,
            numeric_bytes=plan.values.nbytes+lag.nbytes+model.covariance.nbytes,
            native_compile_and_covariance_s=elapsed,native_dense_covariance_error=cov_error,
            real_joint_nll_error=float(nll_error),low_band_discrete_vs_continuous_error=low_cov_error,
            full_band_discrete_vs_continuous_error=diff,
            max_relative_diagonal_difference_by_channel=by_channel,
            low_band_complex_error_by_channel=channel_error.tolist(),
            low_band_scaled_error_by_channel=(channel_error/channel_peak).tolist()))
    # Direct spectral route: identical primitive measure and observation,
    # no centered stencil, no latent Toeplitz admission or phase interpolation.
    def spectral(nodes,weight):
        return spectral_secondary_model(o,tab,nodes,weight,grid_zero_s=0.,generation=2,
             model_id="CReMA direct secondary covariance",
             spectral_measure_id="independent OMS/TM one-sided midpoint quadrature",**BUDGET)
    started=time.perf_counter()
    direct_model=spectral(f,weights)
    direct_seconds=time.perf_counter()-started
    direct_error=normalized_error(direct_model.covariance,continuous)
    assert direct_error < 5e-10
    # Unequal contiguous segment tiles; use upper blocks and transpose the
    # matching lower blocks, preserving the full nonstationary covariance.
    ranges=((0,1),(1,2))
    tile_budget=dict(max_working_bytes=1_100_000,max_terms=BUDGET["max_terms"])
    reconstructed=np.empty_like(direct_model.covariance)
    max_tile_bytes=0
    started=time.perf_counter()
    for i,left in enumerate(ranges):
        for right in ranges[i:]:
            b=spectral_secondary_covariance_block(o,tab,f,weights,left=left,right=right,
                grid_zero_s=0.,generation=2,model_id="CReMA direct secondary covariance",
                spectral_measure_id="independent OMS/TM one-sided midpoint quadrature",**tile_budget)
            assert b.matches(direct_model)
            reconstructed[b.row_slice,b.column_slice]=b.covariance
            reconstructed[b.column_slice,b.row_slice]=b.covariance.T
            max_tile_bytes=max(max_tile_bytes,b.covariance.nbytes)
    tile_seconds=time.perf_counter()-started
    tile_error=normalized_error(reconstructed,direct_model.covariance)
    np.testing.assert_array_equal(reconstructed,direct_model.covariance)
    coarse_model=spectral(coarse_f,coarse_weights)
    direct_quad_error=normalized_error(coarse_model.covariance,direct_model.covariance)
    assert direct_quad_error < 1e-4
    np.testing.assert_allclose(direct_quad_error,quad_error,rtol=1e-5,atol=1e-10)
    oms=weights.copy();oms[:,6:]=0.
    tm=weights.copy();tm[:,:6]=0.
    component_error=normalized_error(spectral(f,oms).covariance+spectral(f,tm).covariance,
                                      direct_model.covariance)
    assert component_error < 5e-12
    # Compare NLL on the same recorded finite observation for both native
    # and direct continuous-frequency covariance, without a new draw.
    sd=np.sqrt(np.diag(continuous))
    z=measured.coefficients/sd
    correlation=continuous/sd[:,None]/sd[None,:]
    ref_nll=.5*(len(z)*np.log(2*np.pi)+2*np.log(sd).sum()+np.linalg.slogdet(correlation)[1]
                +z@np.linalg.solve(correlation,z))
    direct_nll_error=abs(direct_model.nll(measured,**BUDGET)-ref_nll)
    assert direct_nll_error < 1e-7
    # Isolate low-frequency T near-null and the upper Nyquist edge; compare
    # each full covariance block to identical continuous mode weights.
    band_errors={}
    for label,mask in (("low",f<=.016),("upper",f>=.064)):
        ref=continuous_covariance(f[mask],weights[mask],times,direct_terms,a)
        got=spectral(f[mask],weights[mask]).covariance
        err=normalized_error(got,ref)
        assert err < 5e-9
        by_channel={ch:float(np.max(abs(np.diag(got)[[r[1]==ch for r in o.row_labels]]/
            np.diag(ref)[[r[1]==ch for r in o.row_labels]]-1))) for ch in o.channels}
        band_errors[label]=dict(covariance_error=err,diagonal_by_channel=by_channel)
    correlated=correlated_qualification(o,tab,f,weights,coarse_f,coarse_weights,times,direct_terms,a,measured)
    return dict(day=day,correlated_spectral=correlated,composed_delay_max_abs_s=float(delay_error),composed_jacobian_max_abs=float(jac_error),
                continuum_geometry_covariance_error=geom_error,continuum_quadrature_error=quad_error,
                coordinates=o.dimension,interpolation=metrics,
                direct_spectral=dict(full_band_covariance_error=direct_error,quadrature_error=direct_quad_error,
                    component_additivity_error=component_error,nll_error=float(direct_nll_error),
                    compute_s=direct_seconds,output_bytes=direct_model.covariance.nbytes,
                    frequency_count=len(f),band_errors=band_errors,
                    block_reconstruction_error=tile_error,block_compute_s=tile_seconds,
                    largest_tile_output_bytes=max_tile_bytes,block_numeric_budget_bytes=tile_budget["max_working_bytes"]))


def run(directory):
    start = time.perf_counter()
    paths = [directory/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j+1}.oem"
             for j in range(3)]
    direct = GeometricDelays(tuple(read_esa_oem(p,epoch_tcb=EPOCH,expected_sha256=d)
                                  for p,d in zip(paths,HASHES)))
    native = NativeGeometry.from_esa_oem(paths,epoch_tcb=EPOCH,expected_sha256=HASHES)
    f,weights = primitive_quadrature(QUADRATURE)
    coarse_f,coarse_weights = primitive_quadrature(QUADRATURE//2)
    epochs = [covariance_for_epoch(day,direct,native,f,weights,coarse_f,coarse_weights) for day in DAYS]
    return dict(model="reduced independent OMS/TM, illustrative Hartwig levels, ESA CReMA 2.0",
                correlation_fixture="synthetic coherent primitive mode with preserved auto spectra; not in-flight calibration",
                band_hz=list(BAND),sample_rate_hz=FS,segment_samples=8,overlap_samples=4,
                quadrature_midpoints=QUADRATURE,probe_hz=[.001,.003,.008,.016],epochs=epochs,
                elapsed_s=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.orbit_directory),indent=2,allow_nan=False))
