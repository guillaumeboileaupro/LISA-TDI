# LISA-TDI

LISA time-delay interferometry observables, delay operators and detector response.

## Scope

Link measurement and delay contracts, TDI channels, response operators, directional response maps and reproducible time-series and spectral diagnostics.

## Development status

`integer_delay` is a streaming integer-sample reference operation with explicit fill at the leading boundary. It is not a physical time-varying TDI implementation.

The sky-averaged response approximation explicitly used in the 2021 modulated Galactic foreground study is available as a named reference function.

symmetric_noise_psd projects normalized position and integrated acceleration terms into an equal-arm stationary XYZ covariance and A/E/T eigenvalues.

## Technology

Rust-first production on Linux; independent C++20 scientific and CUDA/ROCm backends where justified. Python is a reference, notebook/CLI interface or framework-specific adapter, not the sole production engine. PyO3 binds Rust and pybind11 binds C++; common versioned data contracts, parallel CPU and distributed Slurm/HTCondor task design are required from the start. No unconditional CUDA dependency or silent backend fallback.

Port retarded geometry, TDI path evaluation and angular/broadband kernels to Rust first; use independent C++/GPU kernels for accelerator workloads. Preserve Python reference and explicit native bindings; compare complex XYZ/AET, support masks and near-null errors.

## Dependencies

| Repository | Integration role |
| --- | --- |
| [GW-Core](https://github.com/guillaumeboileaupro/GW-Core) | Spectral integration (optional extra) |
| [LISA-Noise](https://github.com/guillaumeboileaupro/LISA-Noise) | Optional adapter or integration |

## Development

```bash
python3 -m pip install -r requirements-test.txt -e ".[spectral]"
python3 -m unittest discover -s tests -v
```

Linux wheels, Slurm and HTCondor: [build, install and run](docs/PERFORMANCE.md#slurm-htcondor-and-linux-packages-tdi-065).

- [Requirements](SPECIFICATIONS.md)
- [Architecture](ARCHITECTURE.md)
- [Development plan](DEV_PLAN.md)
- [Tasks](TODO.md)
- [Validation](docs/VALIDATION.md)
- [User workflows](docs/USER_EXPERIENCE.md)

## Licence

GPL-3.0-only. See [LICENSE](LICENSE).

### Complex XYZ and AET spectra

Install the integration with the pinned test dependencies above.
`lisa_tdi.channel_basis.xyz_to_aet` and `aet_to_xyz` accept GW-Core
`SpectralMatrix` objects. The basis uses A=(2X-Y-Z)/sqrt(6),
E=(Z-Y)/sqrt(2), T=(X+Y+Z)/sqrt(3). Correlated complex spectra and
channel order are preserved by the corresponding matrix operations.

### Static optical-link covariance propagation

`lisa_tdi.optical_links` propagates a six-link normalized optical path-length CSD into XYZ with a frequency-dependent static equal-arm Michelson transfer. The output is compatible with `xyz_to_aet`. This is not a moving-arm delay solver, laser-noise qualification or proof-mass acceleration topology.

### Moving-arm first- and second-generation Michelson

`lisa_tdi.michelson.michelson_xyz` evaluates noncommuting directed-link delays with explicit phase or Doppler-weighted fractional-frequency conventions and per-channel validity masks. `lisa_tdi.ephemeris` reads checksum-pinned ESA OEM states and solves retarded geometric light times; the heliocentric model is not a full relativistic ranging solution. The two bounded pilots compare laser suppression, a direct-path oracle, unequal TM/OMS noise and exact static Fourier propagation. See [moving-arm qualification and reproduction](docs/MOVING_ARM_VALIDATION.md).

## Directional plane-wave pilot

`lisa_tdi.plane_wave` implements a finite-arm leading-order fractional
frequency response for harmonic strain in a declared Cartesian
polarization frame, with retarded endpoint geometry and TDI-1/TDI-2.
See [plane-wave qualification](docs/PLANE_WAVE_VALIDATION.md) for
the CReMA 2.0 signal/noise experiment, exact command and limitations.
`broadband` adds sampled h_plus/h_cross, with stable cubic secants and
valid-support masks. `sky_response` supplies the full time-local complex
XYZ covariance response to isotropic total one-sided strain PSD.
See [external and broadband qualification](docs/DIRECTIONAL_RESPONSE_VALIDATION.md). Frames, time scales and relativistic delays: [orbit conventions](docs/ORBIT_CONVENTIONS.md). Theory, periodogram and Welch CSDs over one year: [spectra along the orbit](docs/SEGMENT_SPECTRA.md).
`sky_map` contracts the directional response with HEALPix sky maps, with an
explicit frame, ordering and polarization convention. Relativistic corrections
and global nonstationary covariance remain open.

### Rust CPU angular response

Build the independent native crate with `cargo test --manifest-path native/rust/Cargo.toml`, then install the explicit PyO3 extension with `python -m pip install ./native/python`. Call `lisa_tdi.native_sky.isotropic_xyz_response_native(..., workers=4)` for the native angular kernel. Python prepares retarded geometry only; the Rust kernel streams sky terms and computes the entire complex covariance. The independent Python implementation remains an oracle, not the intended production hot path.

### Rust sampled Michelson

The same `native/python` extension exposes `lisa_tdi.native_retarded.michelson_xyz_native`, accepting `TabulatedDelays`, six sender-receiver link records, explicit measurement convention, generation, interpolation degree and worker count. This is a separate native path, not a fallback. See [moving-arm qualification](docs/MOVING_ARM_VALIDATION.md).

### Native secondary-noise pilot dependency

For the diagnostic observation pilots, install the pinned noise and spectral
packages together:

```bash
python -m pip install -r requirements-pilot.txt -e ".[spectral]"
python scripts/secondary_noise_pilot.py --noise-workers 4
python scripts/moving_arm_secondary_pilot.py /path/to/esa/oem --noise-workers 4 --compare-noise-reference
```

The requirements pin LISA-Noise and its Rust/PyO3 extension to the same
revision. The independent Python noise reference is explicit; missing Rust
is not a fallback. See [moving-arm validation](docs/MOVING_ARM_VALIDATION.md).

### Independent stochastic broadband sky draws

The `lisa_tdi.stochastic_sky` interface accepts an explicit total one-sided
strain PSD and sky quadrature, seeded independent polarization/direction
draws, and native frozen or moving geometry projection. It retains the
latent origin, band, sample grid and SHA-256 identities. The bounded
qualification is described in [stochastic sky validation](docs/STOCHASTIC_SKY_VALIDATION.md).
Signal-only, noise-only and mixed records are covered in [signal and noise observations](docs/SIGNAL_NOISE_MIXTURE.md),
and the Galactic foreground in [orbital modulation](docs/GALACTIC_FOREGROUND.md).
