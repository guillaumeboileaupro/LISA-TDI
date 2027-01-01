# Moving-arm Michelson qualification

## Measurement and delay conventions

The six labels (12, 21, 13, 31, 23, 32) are sender-receiver. Literature often uses the inverse convention. All times are seconds relative to one declared TCB epoch. The delay evaluated at reception is

```text
D_ij x(t) = x(t - tau_ij(t))
F_ij y(t) = (1 - dot(tau_ij)(t)) y(t - tau_ij(t))
```

The latter is for fractional-frequency perturbations relative to a common carrier. In a chain, both delay and rate are evaluated at the preceding retarded time. The chain is ordered outermost first; no rearrangement or sum of delays evaluated at the original time is performed. This follows the derivative of a delayed phase (Bayle, Hartwig and Staab, [arXiv:2103.06976](https://arxiv.org/abs/2103.06976), [PRD 104, 023006](https://doi.org/10.1103/PhysRevD.104.023006)). The path definition is the walking-path Michelson convention of [PyTDI](https://lisa.pages.in2p3.fr/LDPG/wg6_inrep/pytdi/content/standard-combinations.html) and consistent with Tinto et al., [arXiv:2212.05967](https://arxiv.org/abs/2212.05967). For spacecraft 1 the two X1 paths are 13121 and 12131, and the two X2 paths are 131212131 and 121313121. Paths are read backwards from reception; Y and Z are cyclic.

`michelson_xyz` evaluates each prefix delay, then performs **one** local barycentric interpolation of the original link record. It returns explicit validity masks per channel; invalid output is NaN. No circular padding, extrapolation or reuse of interpolated records. Phase and fractional frequency are distinct contracts. Degree 15 is the reference default, not an accuracy claim near Nyquist. The qualification pilot restricts the source band to 0.04 times the sampling frequency; interpolation error must be requalified for broader bands or different sampling. For static nonreciprocal propagation, the complex Fourier transfer factors commute and can use cancellation-stable expm1 factors.

## Orbital input

The three OEM files are from the official [ESA LISA science orbit repository](https://github.com/esa/lisa-orbit-files/tree/main/crema_2p0/tcb_time_scale/mida-20deg), CReMA 2.0, MIDA -20 deg, reference repository commit `bf87d559f67c5ac65a32418471a9a9d41012a166`. They contain heliocentric SUN/EME2000 positions and velocities in km and km/s with TCB coordinate-time tags. Select the ordinary 3-day oversampled files (not the no-oversampling or hourly/minute files). The pilot pins exact SHA-256 digests and Git blob IDs:

| Spacecraft | SHA-256 | Git blob |
| --- | --- | --- |
| 1 | 59a662a2a57fffdac10f339417b3d437d1f1c46a2af7cab75dffd699a28096cb | d9e573066f5e6e15e556e64883a32d1e7c46e1da |
| 2 | 3e3ddabe5b27e233095136846bd50ea9fcd5939855dc52ad6464654fa5bb21f0 | 3305b2212b9b8752312644e0ae590fbd03c86213 |
| 3 | 4be88fdd1ae5c00b22d1955a03a8b126ccb94979884a0c2bd09f72c00dbb4633 | 614b31ab49a797b65d04f23d79a8b48d02065540 |

The degree-seven Hermite interpolant uses four adjacent position/velocity states. The one-way light time solves the retarded Euclidean light-cone equation by fixed point, using a moving emitter and receiver, and its rate is derived by implicit differentiation. This is a geometric approximation in the supplied heliocentric coordinate frame. It is **not** a barycentric relativistic light-time solution: solar barycentric motion, Shapiro delay, proper time, pseudorange, ranging error, onboard filtering and clock effects are not included. Time interpolation of the orbit itself has not yet been compared against the dense ESA hourly/minute files or LISA Orbits. Agreement between direct evaluation and the 20 s Hermite delay table only measures numerical interpolation within this model, not the true ranging accuracy.

## Reproduce

Install:

```bash
python -m pip install -r requirements-pilot.txt -e ".[spectral]"
python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/moving_arm_laser_pilot.py /path/to/esa/oem
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/moving_arm_secondary_pilot.py /path/to/esa/oem
```

The source files and generated time series are not committed. The optional GitHub Actions workflow 'ESA moving-arm reference (manual)' retrieves these three small pinned files only on explicit dispatch; regular CI uses local unit fixtures. These scripts generate a single finite periodic Gaussian realization in an explicit band, evaluate the link noise at its actual retarded time, and then apply sampled nonperiodic TDI. Separate independent random seeds are used for laser and secondary drivers.

## Local verification, 2026-12-29

29 repository unit tests passed. In addition to equal-arm regression: the affine-delay fixture checks noncommutativity and the chain Jacobian analytically; halving all arm rates scales TDI-1 RMS by about 2 and TDI-2 by about 4; unweighted frequency delay is a deliberate negative control. Static nonreciprocal laser transfer cancels to numerical precision. A sampled sinusoid agrees with the independent stationary Fourier response. Other tests cover finite-support interpolation, low-frequency scaling, polynomial state interpolation, analytic moving-source light cone, checksum and unit conversion.

Both pilots use 16,384 points at 2 Hz (8,192 s), with 16,260 jointly valid samples after transient masking, TCB epoch 2038-01-01. The six initial geometric light times range from 8.281711 to 8.324716 s, with directed asymmetries up to 1.576 ms. The arm rate magnitudes are of order 10^-8 s/s. Laser ASD is 30 Hz/sqrt(Hz) divided by a 1064 nm carrier frequency; the laser simulation is restricted to 1-40 mHz. The nominal secondary noise simulation is band-limited to 1-80 mHz.

| Laser-only measurement RMS (fractional frequency) | X | Y | Z |
| --- | ---: | ---: | ---: |
| TDI-1 | 2.3610e-21 | 1.9974e-21 | 2.6642e-22 |
| TDI-2, unweighted (negative control) | 1.1736e-21 | 1.0207e-21 | 5.1994e-22 |
| TDI-2, frequency weighted | 6.2791e-27 | 1.3671e-26 | 1.7005e-26 |
| Direct path commutator oracle | 3.6047e-27 | 1.2651e-26 | 1.6231e-26 |
| Sampled TDI-2 minus oracle | 5.1345e-27 | 5.0852e-27 | 5.0705e-27 |

The direct oracle telescopes the two eight-link paths and evaluates their difference with expm1. The residual is close to the numerical precision floor, especially for X. Do not interpret the ratios as a demonstrated mission-level laser suppression or precision of the ephemeris light times. The maximum table-versus-direct delay discrepancy was 3.91e-14 s (rate discrepancy 2.86e-15), within one geometric light-time model.

## Secondary noise and non-diagonal AET covariance

The reduced secondary measurement model of Hartwig et al., [arXiv:2303.15929](https://arxiv.org/abs/2303.15929), Eqs. 2.18-2.22, uses six independent optical metrology drivers and six independent test-mass drivers; opposite links share their test-mass drivers. The unequal illustrative amplitudes are taken from Eq. 3.1 with the receiver-first labels reversed into the repository convention. The delayed test-mass phase derivative is propagated using the same weighted retardation. This is a controlled extension of the reduced stationary link model, not a split-interferometry measurement model.

The pilot compares the sampled static result to direct Fourier multiplication using the same underlying stochastic realization, then propagates the same drivers with time-dependent delays. It also checks linear closure after combining laser and secondary noise. For the realized secondary and laser noise:

| Observable RMS | A | E | T |
| --- | ---: | ---: | ---: |
| Secondary noise | 1.5928e-20 | 1.5760e-20 | 2.5137e-20 |
| Laser residual | 1.0465e-26 | 1.4894e-26 | 1.3569e-26 |

The static time-domain/Fourier relative RMS disagreement was below 1.5e-13 in XYZ. Moving-versus-midpoint-frozen relative RMS differences were approximately 1.52e-5, 1.50e-5 and 3.25e-5. Combined-minus-separate relative RMS closure was below 1.6e-9, accounting for finite precision when adding the much larger laser noise to secondary drivers. The AET empirical periodogram obeys discrete mean-square closure. At four orbital epochs, the frozen theoretical covariance is complex and generally non-diagonal; at 10 mHz the magnitude of AE coherency is about 0.12 and ET about 0.23 for the stated unequal levels. These are frozen-time CSDs, not an assertion of stationarity for a moving detector. The single-record periodogram is not the theoretical PSD.

The six-link time record consumes 786,432 bytes. Local pilot runtime was approximately 8 s for laser and 12 s for secondary (single BLAS thread); observed peak process RSS below 51 MiB. No large generated datasets or external OEM files are included.

## Remaining qualification

Dense orbits and relativistic delays are in [orbit conventions](ORBIT_CONVENTIONS.md),
optical-bench, ranging, filter and clock equations in
[compiled response](COMPILED_RESPONSE_VALIDATION.md), and the response in
[directional qualification](DIRECTIONAL_RESPONSE_VALIDATION.md). TDI on time series
simulated by LISA Instrument is [below](#tdi-on-measurements-simulated-by-lisa-instrument).

## Rust sampled-delay and Michelson qualification

The [ESA manual pilot 52422371296](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52422371296) on commit `63e10b5a4cd10093fd54b47820a90a2527264cb5` passed all steps. Same checksum-pinned geometrical CReMA orbit inputs and 16,384 laser samples, 16,260 jointly valid samples. Rust independently evaluates Hermite delay values and rates, noncommuting beam prefixes, and locally centered barycentric link interpolation with per-channel support. One- and four-worker results match bitwise, including validity. The native implementation rejects delay queries outside the ephemeris; it does not solve the orbit light cone itself.

| Observable | Max absolute Rust vs Python | 1 worker | 4 workers |
| --- | ---: | ---: | ---: |
| TDI-1 fractional frequency | 1.57e-28 | 0.05766 s | 0.03290 s |
| TDI-2 fractional frequency | 2.14e-28 | 0.09874 s | 0.04579 s |
| Unweighted laser negative control | 2.08e-28 | 0.09555 s | 0.04437 s |

The TDI-2 residual was checked against the exact geometric path oracle, and the absolute RMS acceptance of 1e-24 was met. The negative control is the same fractional-frequency input without Doppler weights, not a calibrated phase observation. Timings include Python conversion and bindings, not the orbit solver. Overall laser pilot 4.626 s and 77,700 KiB peak RSS (includes Python and native runs). Single run, not a statistical scaling benchmark. Still open: full native light-cone/orbit solver, broadband, genuine calibrated phase inputs on ESA (synthetic phase is tested), realistic multi-noise observations, GPU and distributed execution.

## Native LISA-Noise integration

The static and moving secondary pilots now consume LISA-Noise commit
`99b5376fe53b657342caad0f7d3f0cd4cff3e9b2` and its matching PyO3 package,
both pinned in requirements-pilot.txt. The geometry and TDI measurement
operators in these pilots remain unchanged. The native secondary model
has separate standalone/extension evidence in
[LISA-Noise run 52478312982](https://github.com/guillaumeboileaupro/LISA-Noise/actions/runs/52478312982).

The static pilot compares native and independent Python link CSDs before
sampling. Do not expect identical individual draws from equal degenerate
covariance matrices with independent eigensolver factorizations; compare
ensemble/model consistency instead. The moving pilot has explicit
independent TM/OMS drivers and can therefore use exactly the same random
standard-normal variables. Compare the two backend runs with:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/secondary_noise_pilot.py --noise-workers 4
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/moving_arm_secondary_pilot.py /path/to/esa/oem --noise-workers 4 --compare-noise-reference
```

The acceptance thresholds are 2e-14 relative on driver PSDs,
3e-14 scaled by the local covariance maximum for frozen link CSDs,
1e-11 relative time-series RMS per AET channel, and 3e-11 for empirical
CSD L2 errors normalized by the geometric mean of the auto-spectrum
norms. Explicit `--noise-backend python` retains the independent
reference. The pinned ESA integration evidence below closes this bounded checkpoint.

### Integration evidence

Both [normal CI 52479094650](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52479094650)
and [ESA reference 52479094671](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52479094671)
passed on PR head `5f4778f00b6f37c2449b677b67fc40bbfb33679f`; merged
as `2989669fdd8a53baa9680cf56eee36d5e1312ac9`. All previous laser,
directional, broadband, angular and independent DDPC/PyTDI checks also passed.

| Native-vs-Python comparison | Observed maximum error |
| --- | ---: |
| Static link CSD, scaled | 1.07865e-15 |
| Moving pilot driver PSD, relative | 1.00515e-15 |
| Four-epoch frozen link CSD, scaled | 6.16500e-16 |
| Same-seed moving A time-series RMS, relative | 5.00396e-16 |
| Same-seed moving E time-series RMS, relative | 4.91778e-16 |
| Same-seed moving T time-series RMS, relative | 3.36134e-16 |
| Empirical moving AET CSD, max auto-scaled L2 | 3.01681e-16 |

Static mean 32-realization periodogram/model ratios: A 1.00321825,
E 1.00534626, T 0.99970802; mean-square Parseval closure passed.
Moving frozen time-domain vs exact Fourier maximum relative RMS
1.398e-13, linear combination closure 1.503e-9, and motion vs frozen
relative RMS values 1.521e-5, 1.503e-5, 3.247e-5 for XYZ. These validate
only the reduced secondary noise and the existing geometric model.
No new physical moving-arm stationary-PSD claim is made.

## Static link noise in the time domain against the analytic CSD

`scripts/static_link_noise_pilot.py` needs no orbit file. It draws independent
test-mass and optical noises, builds the six links, applies the sampled TDI
operator, then compares XYZ and AET periodograms with the analytic covariance. The
earlier stationary pilot applied the transfer in frequency, skipped the zeros and
compared auto-spectra only.

Each record is one full period (16384 s at 2 Hz) of all 1294 modes from 1 to 80 mHz,
so there is no window leakage. Two cases, each with TDI-1 and TDI-2 and 64 records:
equal arms (8.342 s) with equal levels, and six unequal light times (8.25 to 8.43 s)
with unequal levels.

| Check, worst of the four runs | Equal arms | Unequal arms |
|---|---:|---:|
| Sampled TDI against the analytic transfer, same draws, over band RMS | 1.2e-12 | 1.3e-12 |
| Power at the transfer zeros over the band mean | 7.8e-25 | no exact zero |
| Mean periodogram against the model, full matrix, standard errors | 2.3 | 2.3 |
| Largest coherence between AET channels | 1.3e-14 | 0.998 |
| Largest imaginary part of that coherence | 1.1e-15 | 0.35 |

The comparison sees errors in the cross-spectra. For unequal arms, in AET, dropping
them from the model gives a disagreement of at least 37 standard errors, and
reversing their phase at least 69.

With unequal arms and levels, noise in A, E and T is correlated and its CSD is
complex: the usual diagonal A/E/T noise model does not apply.
T also carries signal, see [spectra along the orbit](SEGMENT_SPECTRA.md).

Single local run: 65 s, 122 MiB. CI uses 16 records. Limits: static arms, reduced
test-mass and optical noise, illustrative levels, no laser noise.
[Measurements](results/static-link-noise.json).

## TDI on measurements simulated by LISA Instrument

`scripts/simulated_measurement_pilot.py` simulates SCI, REF and TMI carriers with LISA
Instrument 2.3.0 on CReMA light times: lasers locked as N1-12, test-mass, backlink and
readout noise at the simulator defaults, its onboard filter, samples at 4 Hz. This TDI
(`lisa_tdi.intermediary.eta_links`, then the native Michelson) and PyTDI 2.1.0 process
the same samples. The A, E and T spectra are then compared with the LISA-Noise carrier
model seen through the same Hann window.

Record: 13.7 h from day 30, 12 disjoint segments of 4096 s, 2 to 100 mHz. Amplitudes
are relative to the total noise of each channel; medians over frequency, worst channel.

| TDI-2 check | Result |
|---|---:|
| This TDI minus PyTDI | 4.8e-7 |
| Same, largest value, next to a TDI zero | 9.8e-4 |
| Laser noise left | 6.5e-5 |
| Laser noise left, largest value, next to a TDI zero | 0.067 |
| Laser noise left if the 4.5 s filter delay is ignored | 0.19 |
| Full CSD against the model, standard errors | 1.4 |
| Same with PyTDI | 1.4 |
| Same if the model omits backlink noise | 3.6 |

Before TDI, laser noise is 7.6e5 times the other noises in SCI 12. TDI-1 leaves laser
noise at 43 to 76 % of the total, as expected with moving, unequal arms; without
lasers, its spectrum agrees with the model within 1.2 standard errors.

**Precision defect found and fixed.** The sampled Michelson computed interpolation
positions as absolute sample indices. Their rounding error doubles each time the
record length doubles: on this record, the difference from PyTDI was 2.1e-4 instead of
4.8e-7. Delays are now kept apart from the index, in Python and in Rust. Shorter
earlier pilots were less affected; their committed results were not recomputed.

Single local run: 88 s, 1.5 GiB. CI uses two segments. Limits: one seed, 12 segments, so
the spectrum is tested to about 3 %; clock, ranging, sideband and jitter noises are
off; light times are geometric.
[Measurements](results/simulated-measurements.json).

## Clocks, sidebands and measured ranges, simulated by LISA Instrument

`lisa_tdi.clock_correction` removes clock noise from sampled TDI with the sideband
beatnotes. It is the time-domain form of the correction used by the spectral kernel.
On 57 tones, one in each primitive noise, with moving arms and arbitrary beatnotes, it agrees with
nested equations within 2e-14 (`tests/test_sampled_clock_correction.py`).

`scripts/simulated_clock_pilot.py` applies it to LISA Instrument 2.3.0: locked lasers, three
clocks with frequency offsets up to 6.25e-7, drifts and noise, modulation noise, all readout noises,
test-mass and backlink noise, and pseudoranges with 0.9 m/sqrt(Hz) of noise and 1 m of
bias on every link. The processing uses simulated measurements only. Ranges are smoothed
with one polynomial of degree 6 per link.

Record: 13.7 h from day 30, 12 segments of 4096 s, 2 to 100 mHz, TDI-2. Amplitudes are
relative to the total noise; medians over frequency, worst channel.

| Check | Result |
|---|---:|
| Clock noise before correction | 1.6 |
| Same, largest value, next to a TDI zero | 64 |
| Clock noise after correction | 3.9e-03 |
| Laser noise left, with ranging noise and 1 m biases | 1.8e-02 |
| Reciprocal backlink noise and longitudinal jitter left | 1.7e-05 |
| Full CSD against the LISA-Noise sideband model, standard errors | 2.2 |
| Modulation noise alone against the model, standard errors | 2.1 |

The simulator generates modulation noise about 10 % above its nominal A^2 f^(2/3) curve,
because of a digital approximation. The model uses the generated spectrum; with the nominal
curve, modulation noise alone disagrees by 5.7 standard errors.

Single local run: 6 min for five simulations, 4.0 GiB. CI uses two segments. Limits: one
seed and 12 segments, so the spectrum is tested to about 3 %; angular jitter and
tilt-to-length coupling are off, since LISA-Noise does not model them; levels are the
simulator defaults. The correction is in Python only.
[Measurements](results/simulated-clocks.json).
