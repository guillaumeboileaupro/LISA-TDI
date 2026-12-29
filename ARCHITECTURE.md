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

Python; optional Rust and C++ numerical kernels. CPU execution is the reference path when applicable. Accelerator and distributed execution are tested independently when implemented. Lightweight fixtures support independent development and avoid unnecessary runtime coupling.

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
