# Validation

`integer_delay` is a streaming integer-sample reference operation with explicit fill at the leading boundary. It is not a physical time-varying TDI implementation.

| Qualification | Evidence |
| --- | --- |
| Contract tests | Valid and invalid inputs, units, dimensions and schema compatibility. |
| Numerical checks | Explicit reference equations or calculations, independent fixtures and tolerances. |
| Integration | Versioned dependencies and reproducible end-to-end examples. |
| Performance | Input size, CPU/GPU model, wall time, peak memory, precision and scaling. |
| Release | Linux installation, artifact integrity and documented limitations. |

## Domain-specific checks

- TDI-01: Define link orientation, channel identifiers, sampling and interpolation, delay composition and physical units.
- TDI-02: Develop reproducible operator composition and documented TDI observables with reference-case testing.
- TDI-03: Represent response conventions, sky coordinates, polarization, time and frequency axes; validate isotropic and directional reference cases.
- TDI-04: Use configurable link-level inputs to generate TDI time series and spectra without requiring a specific noise implementation.
- TDI-05: Check delay composition, channel transformations, spectral normalization, numerical convergence, noise propagation and physical reference comparisons.
- TDI-06: Measure native CPU/GPU opportunities, memory scaling and numerical agreement before release.

Scientific results and performance targets are not established by documentation or contract tests alone.

## Analytic spectral reference

- TDI-05.1: Eq. (36)-(37) of [Boileau et al. (2021), arXiv:2105.04283v2](https://arxiv.org/abs/2105.04283v2). Tests verify covariance eigenvalues, trace, quarter-cycle phase and low-frequency T-channel optical and acceleration limits, with relative tolerance 1e-12 where applicable.
- The phase uses one-way light travel time. The T eigenvalue is evaluated without subtraction of nearly equal PSDs. This is a stationary equal-arm reference, not a delay-chain implementation, unequal-arm response, full LISA covariance or independently reproduced scientific forecast.

## Spectral research reference

- TDI-03.1 / TDI-04.1: Eq. (25) of [Boileau et al. 2021](https://arxiv.org/abs/2105.04283v2) is tested at multiple phases, including low-frequency and high-frequency limits.
- Equation (24) uses 3 H0^2/(4 pi^2 f^3). For a total one-sided strain ASD-squared convention using 3 H0^2/(2 pi^2 f^3), the matching response power is R/2. This is an explicit conversion of conventions, not a claim that the approximation constitutes a validated moving-arm detector response.

## Complex XYZ/AET covariance (TDI-05.1)

The explicit orthonormal convention in `channel_basis` is
A=(2X-Y-Z)/sqrt(6), E=(Z-Y)/sqrt(2), T=(X+Y+Z)/sqrt(3).
GW-Core schema 1 propagates the full complex one-sided matrix, with
S_ij=E[X_i X_j*]. Channel order is checked, and the same amplitude unit
is preserved. Tests use independent complex-vector and diagonal-noise
fixtures, round trips, equal-arm eigenvalues, low-frequency T suppression
and Welch estimation before versus after changing basis. Relative
tolerance 1e-12 is used for spectral comparisons, with a scale-relative
absolute tolerance near zero. Very small equal-arm T eigenvalues should
still be evaluated by the analytic stable formula, not by cancellation
of rounded XYZ spectra.

The shared contract cannot identify the physical TDI generation, moving
arm response or link-level noise model. Those acceptance checks remain open.

## Static optical link transfer

Directed links are sender, receiver in order 12, 21, 13, 31, 23, 32. For D = exp(-2 pi i f L/c), the X row is (1-D^2)(y31 + D y13 - y21 - D y12), with cyclic Y and Z. Propagation uses W C W^H. Equal uncorrelated optical powers give the analytic XYZ auto and cross powers in the existing equal-arm reference. Four frequencies from 1e-6 to 0.018 Hz agree to 2e-14 relative tolerance in XYZ, with AET cancellation checked using 2e-15 times the A/E power as an absolute tolerance. A separate complex rank-one input compares the direct cyclic formula, including exact DC cancellation and cross phase. This is additive optical noise only; integrated acceleration requires a separately justified proof-mass transfer. No moving-arm or laser-noise qualification is implied.

## Finite-arm plane-wave qualification

See [PLANE_WAVE_VALIDATION.md](PLANE_WAVE_VALIDATION.md) for the equation,
reference conventions, tests and bounded ESA orbit experiment. The
directional response remains restricted to harmonics and leading-order
GW physics on geometric ephemerides; no independent simulator agreement
or broadband isotropic response is claimed.

## Independent directional response

See [directional validation](DIRECTIONAL_RESPONSE_VALIDATION.md) for the external simulator, broadband and angular convergence pilots and their limitations.

## Independent stochastic SGWB realization

See [stochastic sky validation](STOCHASTIC_SKY_VALIDATION.md) for physical normalization, Rust projection, finite-window CSD estimates and bounded CReMA ensemble evidence.
