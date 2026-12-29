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

## Implementation sequence and acceptance

Own measurement links, delay composition and LISA channel response. Consume noise and source contracts, not statistical inference implementations.

Start with contracts and independently runnable synthetic fixtures. Implement model families in isolation; integrate only compatible interfaces. Run scientific reference comparisons separately from software checks.

| Checkpoint | Parent | Work | Acceptance evidence |
| --- | --- | --- | --- |
| TDI-01.1 | TDI-01 | Specify directed links and time-dependent delays | Define link signs, evaluation time, interpolation and composition order; test constant delays and changing arm lengths independently. |
| TDI-02.1 | TDI-02 | Implement generation-specific TDI combinations | Document the link sequences and basis conventions; compare independent calculations under static-arm and time-dependent cases, including laser noise residuals. |
| TDI-03.1 | TDI-03 | Develop directional response maps | Define sky frame, polarization, time/frequency grids and HEALPix ordering. Test isotropic and simple multipole inputs and resolution convergence. |
| TDI-04.1 | TDI-04 | Build SGWB injection and channel diagnostics | Use independent synthetic signal/noise fixtures. Check time-series sampling, PSD/CSD normalization and signal-only/noise-only/combined consistency. |
| TDI-05.1 | TDI-05 | Validate complex channel-basis covariance | Compare channel transformations to explicit matrix multiplication and check low-frequency cancellation, cross-channel phase and non-diagonal noise. |

Record the exact test command, input/model versions, expected quantities and tolerance rationale in the validation documentation. Mark a checkpoint complete only when its required evidence exists.

## Directional finite-arm qualification sequence

| Checkpoint | Dependency | Acceptance |
| --- | --- | --- |
| TDI-03.2a / TDI-04.1a | GeometricDelays, retarded Michelson | Static endpoint/transfer reference, moving direct-vs-sampled and mixed complex CSD closure (internal). |
| TDI-03.2b | Independent simulator and matched frames | Link-by-link and XYZ/AET complex residual, documented numerical tolerances; no division by response zeros. |
| TDI-03.2c / TDI-03.2d | Independent response reference | Broadband support and convergence; quantify velocity-dependent physical corrections separately. |
| TDI-03.3 / TDI-03.4 | TDI-03.2b | Solid angle and polarization convention, isotropic limit and convergence, independent multipole check. |
| TDI-04.1b / TDI-05.2 | GW-Core provenance, LISA-Noise drivers and TDI-03.3 | Separate component seeds, explicit segment duration/band and response, complex CSD including finite-realization cross terms, calibrated ensemble uncertainty. |

The full parent milestones remain open until the independent references and
broadband/directional checks are complete.

### Next integration boundary

TDI-03.2b, TDI-03.2c and TDI-03.3 have numerical evidence on the
shared ESA geometry. TDI-03.2e requires independently transformed
orbital/time coordinates and physical light-time comparison.
TDI-03.3a extends angular validation; TDI-04.1c requires calibrated
stochastic sky synthesis and finite-realization covariance before an
inference workflow. No claim of stationary PSD for moving orbits.

## Native production gate

Rust-first production on Linux; independent C++20 scientific and CUDA/ROCm backends where justified. Python is a reference, notebook/CLI interface or framework-specific adapter, not the sole production engine. PyO3 binds Rust and pybind11 binds C++; common versioned data contracts, parallel CPU and distributed Slurm/HTCondor task design are required from the start. No unconditional CUDA dependency or silent backend fallback.

Port retarded geometry, TDI path evaluation and angular/broadband kernels to Rust first; use independent C++/GPU kernels for accelerator workloads. Preserve Python reference and explicit native bindings; compare complex XYZ/AET, support masks and near-null errors.

1. Inventory validated reference kernels and boundary contracts.
2. Implement independent Rust production libraries and C++ scientific/GPU kernels by demonstrated need; expose safe PyO3/pybind11 adapters.
3. Compare against Python/reference physics using versioned constants, data, seeds and tolerances.
4. Measure parallel scaling, memory, deterministic CPU behavior and supported GPU/HPC execution through GW-Compute; preserve Linux-only qualification.

Python-only implementation is not production completion.

### Native secondary-noise integration acceptance (TDI-04.1d)

- Pin the qualified LISA-Noise native binding and Python package to the same
  revision. Do not mix link order, observables or noise conventions.
- Re-run the stationary equal-arm 32-realization consistency experiment with
  native link covariance against the independent formula. Compare model
  covariance rather than individual Gaussian draws across eigenfactorizations.
- Re-run the CReMA moving-arm experiment twice with the same primitive
  standard normal variables, orbit and interpolation. Compare AET time series
  per channel and empirical auto/cross spectra with auto-scaled L2 errors.
- Preserve the frozen-time vs moving distinction, the laser negative/control
  model and the existing scientific acceptance limits. This integrates the
  native secondary spectral kernel; it does not qualify a full instrument,
  new noise physics, or broadband isotropic GW injection.

### TDI-04.1c.1 / TDI-04.1c.2 independent SGWB acceptance

1. Own plane-wave sky projection in Rust. Reuse an independently tested
   GW-Core diagonal Fourier sampler via pinned dependency. One-sided
   total strain PSD S_h is split into independent sky cells and
   polarizations as S_h*w_d/(8*pi), with DC and even Nyquist zero.
2. Keep the physical latent strain origin at the ephemeris coordinate
   origin. Hold the geometry at a declared epoch for frozen Fourier
   draws; retain absolute phase per sky node. Cache native transfer only
   within an explicit byte budget and check bitwise 1/4-worker parity.
3. Independently validate the frozen transfer against direct harmonic
   response and the ensemble CSD against the angular quadrature.
4. For moving observations, cache the exact retarded path states on the
   observation grid with explicit geometry byte budget, synthesize one
   direction's sampled strain and harmonic derivative at a time, and
   reject unsupported retarded endpoints (no periodic wrap/padding).
5. Use paired identical latent realizations for frozen vs moving
   differences. Compare short boxcar empirical CSD to an exact frozen
   finite-window expectation, including positive and conjugated negative
   frequency leakage; validate the oracle with a direct DFT fixture.
6. Record independent realization IDs, source/geometry hashes, bands,
   sample axes, quadrature, response generation, resource measurements,
   normalized CSD errors and limitations. A short local segment is not
   global stationary moving-arm covariance or full physical SGWB
   separation qualification.
