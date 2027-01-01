# SPDX-License-Identifier: GPL-3.0-only
"""Time-domain link noise through time-domain TDI, against the analytic CSD.

Static arms only. Independent test-mass and optical noises are drawn as periodic
records, combined into six links, and sent through the sampled TDI operator. The
XYZ and AET periodograms are then compared, cross-spectra included, with the
analytic covariance. One record is one full period of every mode, so no window
leakage hides the transfer zeros. Fractional frequency only, no signal or laser.
"""
import argparse
import json
import resource
import time

import numpy as np
from gw_core.contracts import FrequencyAxis, SampleAxis
from gw_core.periodogram import Observable, periodogram
from lisa_noise.directed_secondary import DirectedSecondaryNoise, REVERSE, combine_secondary_measurements
from lisa_noise.fractional_frequency import FractionalFrequencyNoise
from lisa_tdi.channel_basis import xyz_to_aet_matrix
from lisa_tdi.michelson import Measurement, michelson_xyz, static_michelson_transfer
from lisa_tdi.retarded import TabulatedDelays
from lisa_tdi.segment_spectra import whitened
from moving_arm_secondary_pilot import levels

AXIS = SampleAxis(2.,32768)
PERIOD_S = AXIS.sample_count/AXIS.sample_rate_hz
BAND = (.001,.08)
# Equal arms put the TDI zeros, multiples of 1/(4 tau), on exact bins.
ZERO_BIN = 491
EQUAL_S = PERIOD_S/(4*ZERO_BIN)
CASES = {"equal arms, equal levels":(np.full(6,EQUAL_S),(FractionalFrequencyNoise(),)*6),
         "unequal arms and levels":(np.array([8.25,8.26,8.35,8.36,8.42,8.43]),levels())}
LEAD,TAIL = 160,16
SEED = 20270102
CHANNELS = {"XYZ":np.eye(3),"AET":xyz_to_aet_matrix()}


def autos(c):
    return np.einsum("...aa->...a",c).real


def draw(rng,f,psd):
    """Independent unnormalized rFFT coefficients of real periodic records."""
    z = rng.normal(size=psd.shape)+1j*rng.normal(size=psd.shape)
    return z*np.sqrt(AXIS.sample_rate_hz*AXIS.sample_count*psd/4)


def significance(samples):
    """Largest distance of the mean from identity, in standard errors.

    One matrix per record. Real and imaginary parts are tested separately.
    """
    mean = samples.mean(axis=0)-np.eye(3)
    i,j = np.triu_indices(3)
    k,m = np.triu_indices(3,1)
    error = np.sqrt(len(samples))
    real = abs(mean[i,j].real)/(samples[:,i,j].real.std(axis=0,ddof=1)/error)
    imag = abs(mean[k,m].imag)/(samples[:,k,m].imag.std(axis=0,ddof=1)/error)
    return dict(max_real=float(real.max()),max_imaginary=float(imag.max()))


def case(tau,noise,generation,realizations):
    f = np.fft.rfftfreq(AXIS.sample_count,1/AXIS.sample_rate_hz)
    use = np.flatnonzero((f>=BAND[0])&(f<=BAND[1]))
    band = f[use]
    axis = FrequencyAxis(tuple(band))
    cuts = dict(low_cut_hz=BAND[0],high_cut_hz=BAND[1])
    physical = DirectedSecondaryNoise(noise)
    tm,oms = physical.driver_psds(axis,**cuts)
    transfer = static_michelson_transfer(band,tau,generation=generation)
    links = physical.static_link_spectrum(axis,tau,**cuts).values
    xyz = transfer@links@transfer.conj().swapaxes(1,2)
    delay = np.exp(-2j*np.pi*band[:,None]*tau)
    table = TabulatedDelays(np.array([-LEAD-10.,PERIOD_S+TAIL+10.]),np.tile(tau,(2,1)),np.zeros((2,6)))
    index = np.arange(-LEAD,AXIS.sample_count+TAIL)
    equal = np.ptp(tau)==0
    zeros = np.array([],dtype=int)
    if equal:
        step = ZERO_BIN*(2 if generation==1 else 1)
        zeros = np.flatnonzero(use%step==0)
    keep = np.setdiff1d(np.arange(len(use)),zeros)

    def synthesize(coefficients):
        full = np.zeros((len(f),6),complex)
        full[use] = coefficients
        return np.fft.irfft(full,n=AXIS.sample_count,axis=0)[index%AXIS.sample_count]

    found = {name:[] for name in CHANNELS}
    exact_error,zero_power = 0.,0.
    for seed in np.random.SeedSequence([SEED,generation]).spawn(realizations):
        rng = np.random.default_rng(seed)
        a,b = draw(rng,band,tm),draw(rng,band,oms)
        y = combine_secondary_measurements(synthesize(b),synthesize(a),synthesize(delay*a[:,REVERSE]))
        result = michelson_xyz(y,start_s=-LEAD/AXIS.sample_rate_hz,cadence_s=1/AXIS.sample_rate_hz,delays=table,
                               generation=generation,observable=Measurement.FRACTIONAL_FREQUENCY)
        x = result.xyz[LEAD:LEAD+AXIS.sample_count]
        assert result.valid[LEAD:LEAD+AXIS.sample_count].all()
        # Same draws through the analytic transfer, bin by bin.
        reference = np.einsum("fij,fj->fi",transfer,b+a+delay*a[:,REVERSE])
        error = abs(np.fft.rfft(x,axis=0)[use]-reference)
        exact_error = max(exact_error,float((error/np.sqrt(np.mean(abs(reference)**2,axis=0))).max()))
        for name,basis in CHANNELS.items():
            p = periodogram(x@basis.T,AXIS,tuple(name),Observable.FRACTIONAL_FREQUENCY).spectrum.values[use]
            found[name].append(p)
            if len(zeros):
                zero_power = max(zero_power,float((autos(p[zeros])/autos(p).mean(axis=0)).max()))
    out = dict(modes=len(use),max_error_same_draws_over_rms=exact_error)
    if len(zeros):
        out.update(zero_frequencies_hz=band[zeros].tolist(),max_power_at_zeros_over_band_mean=zero_power,
                   analytic_power_at_zeros_over_band_mean=float((autos(xyz[zeros])/autos(xyz).mean(axis=0)).max()))
    for name,basis in CHANNELS.items():
        model = (basis@xyz@basis.T)[keep]
        p = np.array(found[name])[:,keep]
        scale = np.sqrt(autos(model))
        coherence = abs(model)/scale[:,:,None]/scale[:,None,:]
        imaginary = abs(model.imag)/scale[:,:,None]/scale[:,None,:]
        i,j = np.triu_indices(3,1)
        # Modes are independent, so each record gives one mean over all of them.
        true = whitened(p,model).mean(axis=1)
        row = dict(mean_auto_ratio=(autos(p)/autos(model)).mean(axis=(0,1)).tolist(),
                   relative_scatter_per_bin=(autos(p)/autos(model)).std(axis=(0,1)).tolist(),
                   max_coherence=float(coherence[:,i,j].max()),
                   max_imaginary_coherence=float(imaginary[:,i,j].max()),
                   sigma_from_model=significance(true),
                   sigma_if_cross_spectra_ignored=significance(
                       whitened(p,np.einsum("fa,ab->fab",autos(model),np.eye(3))).mean(axis=1)),
                   sigma_if_phase_reversed=significance(whitened(p,model.conj()).mean(axis=1)))
        out[name] = row
    return out


def run(realizations):
    started = time.perf_counter()
    out = dict(observable="fractional_frequency",sample_rate_hz=AXIS.sample_rate_hz,samples=AXIS.sample_count,
               band_hz=list(BAND),realizations=realizations,cases={})
    for name,(tau,noise) in CASES.items():
        out["cases"][name] = dict(light_times_s=tau.tolist(),
            **{f"TDI-{g}":case(tau,noise,g,realizations) for g in (1,2)})
    out["runtime_s"] = time.perf_counter()-started
    out["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return out


def check(out):
    for name,rows in out["cases"].items():
        for generation in ("TDI-1","TDI-2"):
            row = rows[generation]
            assert row["max_error_same_draws_over_rms"]<1e-9
            assert row.get("max_power_at_zeros_over_band_mean",0)<1e-18
            for basis in CHANNELS:
                assert max(row[basis]["sigma_from_model"].values())<4.5
            if name.startswith("unequal"):
                assert row["AET"]["sigma_if_phase_reversed"]["max_imaginary"]>10


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--realizations",type=int,default=64)
    result = run(parser.parse_args().realizations)
    print(json.dumps(result,indent=2))
    check(result)
