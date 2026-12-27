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
