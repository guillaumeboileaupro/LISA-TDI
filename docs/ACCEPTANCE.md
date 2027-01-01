# Acceptance review of TDI-01 to TDI-05 (2027-01-01)

Each requirement of [SPECIFICATIONS.md](../SPECIFICATIONS.md) against the evidence in
this repository. "Done" means tests and documentation exist and CI passed on `main`.
It is not a mission-level qualification.

| Task | Status | What is missing |
|---|---|---|
| TDI-01 Link and delay conventions | Done | - |
| TDI-02 Delay operators and channels | Done | - |
| TDI-03 Frequency and directional response | Done | - |
| TDI-04 Signal and noise observations | Open | Mission-calibrated noise levels |
| TDI-05 Spectral and channel consistency | Done | - |

## TDI-01

| Requirement | Evidence |
|---|---|
| Link orientation, channel identifiers | Sender-receiver labels, unknown labels refused; [conventions](MOVING_ARM_VALIDATION.md#measurement-and-delay-conventions) |
| Sampling and interpolation | `test_fractional_stencil_and_boundary`, `test_interpolation_convergence_in_band` |
| Delay composition | `test_noncommuting_affine_delays_and_chain_rule`, against explicit nested maps |
| Physical units | Phase and fractional frequency are separate types; other spectral units are refused by `secondary_xyz_covariance` |
| Coordinates and time scales | [Orbit conventions](ORBIT_CONVENTIONS.md), against LISA Orbits |

## TDI-02

| Requirement | Evidence |
|---|---|
| Reproducible composition | Rust and Python agree within 2.2e-28 in fractional frequency; output does not depend on the worker count |
| Documented observables | X, Y, Z and A, E, T, generations 1 and 2; [paths](MOVING_ARM_VALIDATION.md#measurement-and-delay-conventions) |
| Reference cases | Static and affine arms, laser cancellation, and PyTDI 2.1.0 on moving arms ([comparison](DIRECTIONAL_RESPONSE_VALIDATION.md)) |
| Resources | TDI-2 on 16,384 samples: 0.10 s with one worker, 0.05 s with four |

Only Michelson combinations are implemented. Sagnac and others are not required by
the specification.

## TDI-03

| Requirement | Evidence |
|---|---|
| Conventions, sky, polarization, axes | TDI-03.1, TDI-03.2a, TDI-03.4 |
| Isotropic reference | TDI-03.3, and the monopole of TDI-03.1 |
| Directional reference | TDI-03.2b and TDI-03.3a, against lisagwresponse and PyTDI; 2.8e-8 of the strongest channel at worst |
| Broadband signals | TDI-03.2c |
| Velocity and relativistic effects | TDI-03.2d and TDI-03.2e |

Limits kept: velocity corrections are first order and separate from the default
response; Shapiro delays and clocks
have a Python reference and a native form (TDI-06.2).

## TDI-04

| Requirement | Evidence |
|---|---|
| Configurable link inputs, time series and spectra | `lisa_tdi.mixture`, `michelson_xyz`; noise arrays may come from any source |
| Signal only, noise only, combined | TDI-04.1a, TDI-04.1b, TDI-04.1e |
| Sampling and normalization | TDI-04.1c and its sub-tasks |
| Full measurement topology | 57 noise inputs, clocks, ranging, locking, filters, glitches (TDI-04.1f.2b) |
| Calibrated noise | **Missing.** Levels are illustrative or nominal requirements. TDI-04.1f.2b asks for calibrated ones, and no reference document is available here |

A measured glitch catalogue is missing too. Both need outside data, not code.

## TDI-05

| Requirement | Evidence |
|---|---|
| Delay composition, channel transformations | TDI-01, TDI-02, TDI-05.1 |
| Spectral normalization | TDI-05.2 |
| Numerical convergence | TDI-04.1c.3, TDI-05.2 |
| Noise propagation | TDI-04.1f.1 and TDI-04.1f.2b, against nested equations |
| Physical reference, signal | TDI-03.2b, TDI-03.3a |
| Physical reference, noise | TDI-05.3: LISA Instrument measurements through this TDI and PyTDI ([results](MOVING_ARM_VALIDATION.md#tdi-on-measurements-simulated-by-lisa-instrument)) |

Clock, ranging and sideband noises are also checked on simulated time series
([results](MOVING_ARM_VALIDATION.md#clocks-sidebands-and-measured-ranges-simulated-by-lisa-instrument)).
Angular jitter and tilt-to-length coupling are not modelled.

## Native production gate (TDI-06)

Status on 2027-01-01: **open**. Each criterion of the gate in [TODO.md](../TODO.md):

| Criterion | Status | Evidence or gap |
|---|---|---|
| Retarded geometry in Rust | Done | Orbits, light cones and Shapiro delays: `orbit.rs`, `relativistic.rs` (TDI-06.2) |
| TDI paths in Rust | Done | Sampled eta and Michelson, spectral covariance, split carriers |
| Angular and broadband kernels in Rust | Done | Isotropic, sky maps, sampled strain, velocity corrections, stochastic sky |
| Python reference, explicit binding, no fallback | Done | Native tests are mandatory in CI (`LISA_TDI_REQUIRE_NATIVE`) |
| Complex XYZ and AET, support masks | Done | `test_native_sky`, `test_native_broadband`, `test_native_retarded` |
| Errors near zeros, per channel | Done | 80-bit sum for the sky (TDI-06.3), `near_null_pilot.py` for the spectral kernel, `sampled_strain_pilot.py` for sampled strain |
| Parallel CPU | Done | Same bits for any worker count ([measurements](PERFORMANCE.md)) |
| Bounded memory | Done | Sampled TDI (TDI-06.1), sky and spectral kernels (TDI-06.3), sampled strain (TDI-06.6) |
| Linux build | Done | Wheels and installation test (TDI-06.5) |
| Distributed execution | **Partial** | Slurm and HTCondor on one node (TDI-06.5); no cluster, and no run through GW-Compute |
| CUDA or ROCm | Not required | Decision of 2027-01-01, from the sizes measured in TDI-06.3. Never run on a GPU |
| All production kernels in Rust | Done | The last one was the ranging and laser noise product (TDI-06.7) |

### Modules without a Rust form

- `ranging_beatnote_csd`: algebra on small arrays, about 1 ms. It can stay in Python.
- `segment_spectra.py`, `transient_bias.py`, `frequency_plan.py`: diagnostics and
  planning on small arrays. They can stay in Python.
- No C++ kernel exists, and no measurement asks for one.

### To close the gate

One run of the distributed example on a real cluster. TDI-06.4 (GPU) no longer blocks the
gate; it is reopened if a real workload is too slow on CPU.
