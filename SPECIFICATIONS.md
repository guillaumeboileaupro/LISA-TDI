# LISA-TDI - Requirements

## Purpose

LISA time-delay interferometry observables, delay operators and detector response.

## Deliverables

Link measurement and delay contracts, TDI channels, response operators, directional response maps and reproducible time-series and spectral diagnostics.

## Functional requirements

### TDI-01 - Specify link and delay conventions

Define link orientation, channel identifiers, sampling and interpolation, delay composition and physical units.

### TDI-02 - Implement delay operators and channel combinations

Develop reproducible operator composition and documented TDI observables with reference-case testing.

### TDI-03 - Develop frequency and directional response

Represent response conventions, sky coordinates, polarization, time and frequency axes; validate isotropic and directional reference cases.

### TDI-04 - Compose signal and noise observations

Use configurable link-level inputs to generate TDI time series and spectra without requiring a specific noise implementation.

### TDI-05 - Qualify spectral and channel consistency

Check delay composition, channel transformations, spectral normalization, numerical convergence, noise propagation and physical reference comparisons.

### TDI-06 - Optimize and distribute TDI computations

Measure native CPU/GPU opportunities, memory scaling and numerical agreement before release.

## Quality requirements

- Inputs, units, conventions and supported parameter domains are documented.
- Invalid inputs fail explicitly rather than producing ambiguous results.
- Public interfaces, configuration schemas and release compatibility are tested.
- Numerical claims require reproducible reference calculations and documented tolerances.
- Performance evidence includes elapsed time, memory use, data size and numerical agreement.
- Linux releases include installation and direct-use examples.

## Operational acceptance

The [implementation sequence](DEV_PLAN.md#implementation-sequence-and-acceptance) defines concrete, independently testable checkpoints for the functional requirements. The [backlog](TODO.md#implementation-checkpoints) tracks the corresponding implementation status.
