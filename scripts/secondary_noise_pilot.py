# SPDX-License-Identifier: GPL-3.0-only
"""Small, static equal-arm secondary-noise experiment; no data files written.

Requires GW-Core periodogram and LISA-Noise fractional_frequency modules.
Only the stationary Gaussian, band-limited model is exercised here.
"""
import argparse
import json

import numpy as np

from gw_core.contracts import FrequencyAxis, SampleAxis
from gw_core.periodogram import Observable, periodogram
from gw_core.stochastic import GaussianSpectrumSampler
from lisa_noise.fractional_frequency import FractionalFrequencyNoise
from gw_constants import C_M_S, LISA_NOMINAL_ARM_M
from lisa_tdi.channel_basis import xyz_to_aet, xyz_to_aet_matrix
from lisa_tdi.optical_links import optical_xyz_transfer
from lisa_tdi.secondary_noise import secondary_xyz_covariance


def run(*, noise_backend='rust', noise_workers=1) -> dict:
    axis = SampleAxis(.2, 16384)
    tau = LISA_NOMINAL_ARM_M/C_M_S
    f = np.fft.rfftfreq(axis.sample_count, 1/axis.sample_rate_hz)
    low, high = 1e-4, .08
    mask = (f >= low) & (f <= high)
    model = FractionalFrequencyNoise()
    frequencies = FrequencyAxis(tuple(f))
    noise_args = dict(low_cut_hz=low, high_cut_hz=high)
    links = model.link_spectrum(
        frequencies, tau, backend=noise_backend, workers=noise_workers, **noise_args)
    reference_error = None
    if noise_backend == "rust":
        ref = model.link_spectrum(frequencies, tau, backend="python", **noise_args)
        scale = np.max(np.abs(ref.values), axis=(1,2))
        error = np.max(np.abs(links.values-ref.values), axis=(1,2))
        assert np.all(error <= 3e-14*scale)
        reference_error = float(np.max(error[mask]/scale[mask]))
    xyz = secondary_xyz_covariance(links, tau, generation=2)
    aet = xyz_to_aet(xyz)
    transform = optical_xyz_transfer(links.frequencies, tau)
    transform *= -np.expm1(-8j*np.pi*f*tau)[:, None, None]
    sampler = GaussianSpectrumSampler(links, axis)
    auto = np.diagonal(aet.values, axis1=1, axis2=2).real
    # Exclude tiny transfer-null bins only from ratio diagnostics.
    valid = mask[:, None] & (auto > np.max(auto, axis=0)*1e-14)
    sums = np.zeros_like(auto)
    first = None
    for seed in np.random.SeedSequence(2026).spawn(32):
        coeff = sampler.draw_fourier(np.random.default_rng(seed))
        xyz_coeff = np.einsum("fij,fj->fi", transform, coeff)
        samples = np.fft.irfft(xyz_coeff, n=axis.sample_count, axis=0)
        data = samples @ xyz_to_aet_matrix().T
        p = periodogram(data, axis, ("A", "E", "T"), Observable.FRACTIONAL_FREQUENCY)
        empirical = np.diagonal(p.spectrum.values, axis1=1, axis2=2).real
        np.testing.assert_allclose(empirical.sum(axis=0)*p.frequency_resolution_hz,
                                   np.mean(data**2, axis=0), rtol=1e-12)
        sums += empirical
        if first is None:
            first = data.nbytes
    ratios = np.divide(sums/32, auto, out=np.zeros_like(auto), where=valid)
    mean_ratios = [float(ratios[valid[:, i], i].mean()) for i in range(3)]
    # For Gaussian periodic draws interior periodograms have exponential
    # variance. Aggregate across thousands of bins and 32 independent records.
    np.testing.assert_allclose(mean_ratios, np.ones(3), atol=.02, rtol=0)
    return {"observable": "fractional_frequency", "density_unit": "Hz^-1",
            "model": "Hartwig et al. 2303.15929 Eqs. 2.18-2.22",
            "tdi_generation": 2, "geometry": "static_equal_arm_2.5_Gm",
            "noise_backend": noise_backend, "noise_workers": noise_workers,
            "link_csd_max_scaled_error_vs_python": reference_error,
            "basis": ["A=(2X-Y-Z)/sqrt(6)", "E=(Z-Y)/sqrt(2)", "T=(X+Y+Z)/sqrt(3)"],
            "samples_per_channel": axis.sample_count, "duration_s": axis.duration_seconds,
            "sample_rate_hz": axis.sample_rate_hz, "df_hz": axis.sample_rate_hz/axis.sample_count,
            "band_hz": [low, high], "independent_realizations": 32,
            "bytes_per_aet_record": first, "mean_ensemble_periodogram_to_model": mean_ratios,
            "physical_qualification": "stationary secondary-noise consistency only"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise-backend", choices=("rust","python"), default="rust")
    parser.add_argument("--noise-workers", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(run(noise_backend=args.noise_backend, noise_workers=args.noise_workers), indent=2))
