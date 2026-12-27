# LISA-TDI - Development plan

## 1. TDI-01 - Specify link and delay conventions

Define link orientation, channel identifiers, sampling and interpolation, delay composition and physical units.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 2. TDI-02 - Implement delay operators and channel combinations

Develop reproducible operator composition and documented TDI observables with reference-case testing.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 3. TDI-03 - Develop frequency and directional response

Represent response conventions, sky coordinates, polarization, time and frequency axes; validate isotropic and directional reference cases.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 4. TDI-04 - Compose signal and noise observations

Use configurable link-level inputs to generate TDI time series and spectra without requiring a specific noise implementation.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 5. TDI-05 - Qualify spectral and channel consistency

Check delay composition, channel transformations, spectral normalization, numerical convergence, noise propagation and physical reference comparisons.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 6. TDI-06 - Optimize and distribute TDI computations

Measure native CPU/GPU opportunities, memory scaling and numerical agreement before release.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## Release sequence

1. Qualify the initial interface and independent synthetic fixtures.
2. Implement the domain-specific functionality and compare against documented references.
3. Integrate compatible dependency releases with contract tests.
4. Qualify Linux distribution artifacts and document limitations.
