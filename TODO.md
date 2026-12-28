# LISA-TDI - Backlog

- [ ] **TDI-01 - Specify link and delay conventions**: Define link orientation, channel identifiers, sampling and interpolation, delay composition and physical units.
- [ ] **TDI-02 - Implement delay operators and channel combinations**: Develop reproducible operator composition and documented TDI observables with reference-case testing.
- [ ] **TDI-03 - Develop frequency and directional response**: Represent response conventions, sky coordinates, polarization, time and frequency axes; validate isotropic and directional reference cases.
- [ ] **TDI-04 - Compose signal and noise observations**: Use configurable link-level inputs to generate TDI time series and spectra without requiring a specific noise implementation.
- [ ] **TDI-05 - Qualify spectral and channel consistency**: Check delay composition, channel transformations, spectral normalization, numerical convergence, noise propagation and physical reference comparisons.
- [ ] **TDI-06 - Optimize and distribute TDI computations**: Measure native CPU/GPU opportunities, memory scaling and numerical agreement before release.

## Implementation checkpoints

Complete these checkpoints within their parent tasks; keep the parent open until its acceptance checks are satisfied.

- [x] **TDI-01.1 - Specify directed links and time-dependent delays**: Define link signs, evaluation time, interpolation and composition order; test constant delays and changing arm lengths independently.
- [x] **TDI-02.1 - Implement generation-specific TDI combinations**: Document the link sequences and basis conventions; compare independent calculations under static-arm and time-dependent cases, including laser noise residuals.
- [ ] **TDI-03.1 - Develop directional response maps**: Define sky frame, polarization, time/frequency grids and HEALPix ordering. Test isotropic and simple multipole inputs and resolution convergence.
- [ ] **TDI-04.1 - Build SGWB injection and channel diagnostics**: Use independent synthetic signal/noise fixtures. Check time-series sampling, PSD/CSD normalization and signal-only/noise-only/combined consistency.
- [x] **TDI-05.1 - Validate complex channel-basis covariance**: Compare channel transformations to explicit matrix multiplication and check low-frequency cancellation, cross-channel phase and non-diagonal noise.

## Current implementation evidence

- symmetric_noise_psd projects normalized position and integrated acceleration terms into an equal-arm stationary XYZ covariance and A/E/T eigenvalues. See [validation](docs/VALIDATION.md). Further acceptance checks remain open.

## Current spectral research implementation

- The sky-averaged response approximation explicitly used in the 2021 modulated Galactic foreground study is available as a named reference function. See [validation](docs/VALIDATION.md). Further acceptance criteria remain open.

- TDI-05.1: Complex covariance transformation verified in the explicit channel basis. See `tests/test_channel_basis.py` and [validation](docs/VALIDATION.md).

- TDI-02.1 / TDI-04.1 (partial): Explicit static equal-arm optical-link covariance transfer, including independent reference powers and correlated complex phase. Time-dependent and laser-noise cases, proof-mass topology and time-domain SGWB injection remain open.

- Added explicit historical symmetric A/E/T reference transfer on supplied optical and acceleration spectra; TDI-2 and moving-arm comparison remains open.

## Observation and spectral qualification checkpoints

- [x] Implement static equal-arm X/Y/Z transfer of fractional-frequency link CSDs and the static second-generation factor; compare with the symmetric auto/cross equations and explicitly reject other units (`tests/test_secondary_noise.py`). Reference: [LDC noise equations](https://lisa.pages.in2p3.fr/LDC/_modules/ldc/lisa/noise/noise.html).
- [ ] Compare small generated time-domain link realizations and transferred XYZ/AET periodograms with analytic covariance; validate transfer zeros and complex cross-spectra before unequal/moving-arm and laser-noise cases. Do not equate fractional frequency and strain, or treat T as generally signal-free.

### First bounded secondary-noise experiment

`scripts/secondary_noise_pilot.py` draws 32 independent 16,384-sample records (5 s cadence, 0.1-80 mHz model band, 2.5 Gm static equal arms), propagates six link noises through the generation-2 transfer, and computes measured A/E/T periodograms. Per-record AET sample data are 393,216 bytes, not retained. The mean ensemble periodogram/model ratios were 1.003218, 1.005346 and 0.999708. Discrete mean-square closure was checked for every record. These results validate internal normalization for this finite periodic stationary model, not the moving constellation, laser cancellation or astrophysical observations.

Run from the repository root with `python -m pip install -r requirements-pilot.txt -e ".[spectral]"` and `python scripts/secondary_noise_pilot.py`.

### Moving-arm Michelson implementation and qualification

- [x] Directed, noncommutative retarded operators and generation-specific X1/Y1/Z1 and X2/Y2/Z2 for phase and Doppler-weighted fractional frequency; explicit valid samples and once-per-term interpolation. Static nonreciprocal Fourier transfer with a stable low-frequency limit.
- [x] Check against independent affine-map and static-frequency references, including first-order vs second-order flexing scaling, negative Doppler control and valid-support tests (29 repository tests).
- [x] Two 16,384-sample pilots using checksum-pinned ESA CReMA 2.0 state vectors, unequal and nonreciprocal retarded geometric light times, laser-only and reduced independent TM/OMS drivers. Numerical results, scope and reproducibility in [MOVING_ARM_VALIDATION.md](docs/MOVING_ARM_VALIDATION.md).
- [ ] Qualify relativistic SSB light times, dense orbit interpolation and external LISA Instrument/PyTDI comparison, full optical-bench and clock measurements; keep parent tasks open.
- [ ] Implement and independently test moving finite-arm tensor response and signal plus noise observations before directional and stochastic-background inference.
