# SPDX-License-Identifier: GPL-3.0-only
"""Theory, single periodogram and Welch average of one A/E/T record.

The three results are GW-Core SpectralRecords of different kinds. The expected
value of an estimator is a separate array: the theory seen through the window.
Python reference for diagnostics, not an inference likelihood.
"""
import numpy as np

from gw_core.contracts import FrequencyAxis, SampleAxis
from gw_core.periodogram import Observable, periodogram
from gw_core.spectral_matrix import SpectralMatrix, welch_matrix
from gw_core.spectral_provenance import (
    EmpiricalSampling, SpectralProvenance, SpectralRecord, SpectrumKind)

CHANNELS = ("A","E","T")
OBSERVABLE = Observable.FRACTIONAL_FREQUENCY


def theory_record(frequencies_hz,csd,*,analysis_band_hz,calibration_id,source_id,source_sha256):
    """One-sided theoretical A/E/T covariance density, without any estimator."""
    spectrum = SpectralMatrix(FrequencyAxis(tuple(frequencies_hz)),CHANNELS,OBSERVABLE.value,csd)
    return SpectralRecord(spectrum,SpectralProvenance(SpectrumKind.MODEL,OBSERVABLE,analysis_band_hz,
                                                      calibration_id,source_id,source_sha256))


def empirical_records(aet,sample_axis,*,segment_samples,analysis_band_hz,calibration_id,source_id,source_sha256):
    """Rectangular periodogram of the whole record, and its Hann Welch average.

    Welch segments overlap by half. Both use the same samples, so they are not
    independent of each other.
    """
    meta = dict(analysis_band_hz=analysis_band_hz,calibration_id=calibration_id,
                source_id=source_id,source_sha256=source_sha256)
    single = SpectralRecord.from_periodogram(periodogram(aet,sample_axis,CHANNELS,OBSERVABLE),**meta)
    average = welch_matrix(aet,sample_axis,CHANNELS,OBSERVABLE.value,segment_samples=segment_samples,
                           overlap_samples=segment_samples//2,window="hann")
    return single,SpectralRecord.from_welch(average,observable=OBSERVABLE,**meta)


def expected_estimate(frequencies_hz,csd,*,source_axis,sampling,chunk=64):
    """Expected value of the estimator described by sampling, without scatter.

    The source is a real periodic process on source_axis, with independent
    interior modes at frequencies_hz and one-sided density csd, of shape
    (mode, channel, channel), or (segment, mode, channel, channel) for a
    response that changes from one segment to the next. Each mode is windowed
    and transformed directly, so leakage from both frequency signs is included.
    """
    if not isinstance(source_axis,SampleAxis) or not isinstance(sampling,EmpiricalSampling):
        raise ValueError("expected source axis and estimator metadata")
    if sampling.detrend_mean or type(chunk) is not int or chunk<1:
        raise ValueError("undetrended estimator and positive chunk required")
    f = np.asarray(frequencies_hz,dtype=float)
    c = np.asarray(csd,dtype=complex)
    if f.ndim!=1 or not f.size or c.ndim not in (3,4) or c.shape[-3]!=len(f) or c.shape[-1]!=c.shape[-2]:
        raise ValueError("expected one covariance per source mode")
    if c.ndim==4:
        if len(c)!=sampling.segment_count:
            raise ValueError("expected one covariance per segment")
        # Each segment has the same window, so only the mean covariance enters.
        c = c.mean(axis=0)
    fs,n = sampling.sample_axis.sample_rate_hz,sampling.segment_samples
    df = source_axis.sample_rate_hz/source_axis.sample_count
    index = f/df
    last = (source_axis.sample_count-1)//2
    if (not np.isfinite(c).all() or not np.allclose(index,np.rint(index),rtol=0,atol=1e-9)
            or np.any(np.rint(index)<1) or np.any(np.rint(index)>last)
            or np.any(np.diff(f)<=0) or f[-1]>=fs/2):
        raise ValueError("source modes must be interior grid bins below the record Nyquist frequency")
    j = np.arange(n)
    w = np.ones(n) if sampling.window=="boxcar" else .5-.5*np.cos(2*np.pi*j/n)
    out = np.zeros((n//2+1,)+c.shape[1:],complex)
    for start in range(0,len(f),chunk):
        s = slice(start,start+chunk)
        gain = abs(np.fft.fft(w*np.exp(2j*np.pi*f[s,None]*j/fs),axis=1))**2
        plus = gain[:,:n//2+1]
        minus = gain[:,-np.arange(n//2+1)]
        out += np.einsum("lk,lij->kij",plus,c[s])+np.einsum("lk,lij->kij",minus,c[s].conj())
    scale = np.full(len(out),2.)
    scale[0] = 1
    if n%2==0:
        scale[-1] = 1
    return out*(scale*df/(2*fs*np.sum(w**2)))[:,None,None]


def whitened(estimate,expected):
    """L^-1 P L^-H with expected = L L^H: identity on average if both agree.

    Cross-spectra and their phases enter with the same weight as the autos.
    """
    factor = np.linalg.cholesky(expected)
    half = np.linalg.solve(factor,estimate)
    return np.linalg.solve(factor,half.conj().swapaxes(-1,-2)).conj().swapaxes(-1,-2)
