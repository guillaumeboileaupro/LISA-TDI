# LISA-TDI - Architecture

## Responsibilities

LISA time-delay interferometry observables, delay operators and detector response.

Link measurement and delay contracts, TDI channels, response operators, directional response maps and reproducible time-series and spectral diagnostics.

## Component boundary

Own measurement links, delay composition and LISA channel response. Consume noise and source contracts, not statistical inference implementations.

The implementation owns domain interfaces and scientific validation. Data formats may vary by workload but shared schema versions, units, axes and provenance remain explicit. Native implementations use stable data interfaces and are independently validated. Release dependencies are versioned only when compatible artifacts exist; the initial integration contracts do not imply that dependencies have already been released.

## Dependencies

| Repository | Integration role |
| --- | --- |
| [GW-Core](https://github.com/guillaumeboileaupro/GW-Core) | Planned required integration dependency |
| [LISA-Noise](https://github.com/guillaumeboileaupro/LISA-Noise) | Optional adapter or integration |

```mermaid
flowchart TD
  USER[User workflow] --> API[Public interface]
  API --> IMPL[LISA-TDI implementation]
  IMPL --> OUT[LISA-TDI results and diagnostics]
  IMPL --> DEP0[GW-Core]
  IMPL -. optional .-> OPT0[LISA-Noise]
```

## Execution

Rust-first production on Linux; independent C++20 scientific and CUDA/ROCm backends where justified. Python is a reference, notebook/CLI interface or framework-specific adapter, not the sole production engine. PyO3 binds Rust and pybind11 binds C++; common versioned data contracts, parallel CPU and distributed Slurm/HTCondor task design are required from the start. No unconditional CUDA dependency or silent backend fallback.

Port retarded geometry, TDI path evaluation and angular/broadband kernels to Rust first; use independent C++/GPU kernels for accelerator workloads. Preserve Python reference and explicit native bindings; compare complex XYZ/AET, support masks and near-null errors.

## Versioning

- Independent semantic-versioned releases.
- Version constraints and schema compatibility tests before adding runtime dependencies.
- Native bindings are optional until their platform builds and numerical checks pass.
- No circular dependency between implementation packages.

## Finite-arm response path

`plane_wave` consumes the retarded endpoint geometry from `ephemeris`
and the path ordering and fractional-frequency chain weights from
`michelson`. It returns analytic harmonics in the two-polarization
basis, not time-independent PSD transfer matrices. It does not own
sky populations, noise driver generation or inference. The broadband path consumes explicit sampled strain, optional derivatives
and returns support masks. `sky_response` aggregates the same geometric
path terms in bounded frequency/sky chunks into full time-local complex
XYZ covariance. This is not a stochastic time-series generator or a
stationary PSD for a moving detector.


## Shared physical constants

Consume [GW-Constants](https://github.com/guillaumeboileaupro/GW-Constants) at a pinned compatible catalog version when physical or detector reference values are needed. Do not introduce local duplicates. Keep explicit model parameters, actual orbits, and historical reproduction fixtures distinct from the universal catalog.

The independent `native/rust` crate owns the angular finite-arm response and weighted complex covariance, with frequency-parallel CPU execution and bounded per-direction accumulation. `native/python` is the PyO3 binding. `lisa_tdi.native_sky.isotropic_xyz_response_native` prepares retarded geometry and explicit sky inputs, releases the GIL during native execution, and returns the same complex matrices without silent fallback. The Python orbit/retarded-term preparation remains to be ported and independently qualified.

### Independent stochastic sky projection

`stochastic_sky.IsotropicSkyDraws` consumes the pinned GW-Core independent
Fourier driver contract. It owns the latent sky/polarization normalization,
explicit seeded stream hierarchy and input manifest. RNG and FFT synthesis
use compiled NumPy routines; the detector physics is native.

`native/rust/stochastic.rs` prepares generation-specific retarded path terms
from the native orbit solver. FrozenSkyTransfer stores only active-bin
directional complex transfer values inside a declared cache budget and
projects already weighted latent coefficients through a little-endian
immutable byte adapter. PreparedSkyPaths caches a bounded segment of
retarded geometry; independent directions reuse these states, applying
native strain secants and preserving time support. The Python interface
streams one sampled sky direction at a time and accumulates the separate
native XYZ series. No projected-CSD Gaussian factorization is used for
the physical sky realizations.

Frozen theory, finite-window expected CSD, and moving empirical CSD
remain distinct. The finite-window formula is a reference qualification
oracle and does not establish independent frequency-bin likelihoods.
