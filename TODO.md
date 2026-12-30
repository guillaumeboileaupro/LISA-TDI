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
- [x] Implement the leading-order finite-arm plane-wave link response on retarded geometric orbits, with a stable collinear limit, and compare analytic and sampled moving-arm TDI. Qualify two harmonic signals and mixed secondary/laser noise on ESA CReMA 2.0. See [plane-wave qualification](docs/PLANE_WAVE_VALIDATION.md).
- [x] Compare the leading-order links and both TDI generations with pinned external packages on the same CReMA geometry; implement sampled broadband strain and full isotropic covariance. Physical velocity corrections and true stochastic observations remain open.

## Next directional-response milestones (TDI-03 / TDI-04 / TDI-05)

- [x] **TDI-03.2a**: Implement complex two-polarization harmonic link and XYZ response, retaining origin-to-constellation phase and retarded geometry; verify endpoint equation, static transfer, translation phase, and sampled TDI-1/TDI-2.
- [x] **TDI-03.2b**: Compare leading-order links and AET against a pinned lisagwresponse/PyTDI reference on the same ephemeris, with explicit DDPC receiver-first reversal, ICRS/EME2000 and origin/time conventions; report amplitude/phase error over the 0.1-100 mHz band and near transfer zeros separately.
- [x] **TDI-03.2c**: Implement a time-domain broadband response for arbitrary h_plus/h_cross with support masks and convergence versus oversampling; qualify chirps and many Fourier modes without assuming a stationary transfer.
- [ ] **TDI-03.2d**: Evaluate physical velocity-dependent GW response corrections using van der Steen et al., [arXiv:2509.10038v3](https://arxiv.org/abs/2509.10038v3); separate them from frequency-delay Jacobians. Compare residual SNR and phase for loud MBHBs, do not claim these corrections from geometric delays.
- [x] **TDI-03.3**: Integrate polarization-summed complex channel response over an explicit solid-angle quadrature; validate polarization rotation, total weight 4*pi, quadrature refinement, equal-arm stationary isotropic limit, and nonzero T signal. Record the strain/polarization PSD convention.
- [ ] **TDI-03.4**: Extend sky response to HEALPix with explicit frame/RING-NEST ordering and diffuse sky-map weights; validate monopole and independent spherical harmonic fixtures before combining with Galactic foregrounds.
- [x] **TDI-04.1a**: Verify deterministic mixed observations and complex CSD cross-term closure using two directional harmonics and separately seeded secondary/laser drivers on CReMA 2.0.
- [ ] **TDI-04.1b**: Generate independent broadband isotropic SGWB, noise-only, Galactic foreground and mixed observations on common support; compare empirical segment CSDs to time-local response with documented spectral leakage, uncertainty and stationarity diagnostics.
- [ ] **TDI-05.2**: Quantify AET response and full CSD over orbital segments, separating theory, periodogram and Welch estimates using GW-Core metadata; quantify interpolation and quadrature precision, peak memory and wall time.


### Evidence for TDI-03.2b / TDI-03.2c / TDI-03.3

See [directional qualification](docs/DIRECTIONAL_RESPONSE_VALIDATION.md).
42 local tests; independent lisagwresponse/PyTDI comparison, broadband
32-mode refinement and CReMA 2.0 angular quadrature at four epochs.
The external comparison is on shared heliocentric geometry, not an
independent SSB or relativistic orbit model. Keep TDI-03, TDI-04 and
TDI-05 open.

- [ ] **TDI-03.2e**: Compare physically transformed ICRS/EME2000 and SSB orbit/time conventions and relativistic delays against official simulator inputs. Include dense orbital samples and independent pseudorange model.
- [ ] **TDI-03.3a**: Compare directional covariance maps against independent angular response implementation on denser frequency and orbital epoch grids, including nearly collinear links and transfer zeros. Preserve per-channel absolute/scaled error and complex CSD.
- [ ] **TDI-04.1c**: Implement and verify physically normalized independent sky/polarization Fourier draws, with finite duration and support margins; compare ensemble complex CSD to time-local quadrature before any SGWB component separation.

## Native-first architecture correction

- [ ] **Native production gate**: Port retarded geometry, TDI path evaluation and angular/broadband kernels to Rust first; use independent C++/GPU kernels for accelerator workloads. Preserve Python reference and explicit native bindings; compare complex XYZ/AET, support masks and near-null errors. Record owned native API, shared data schema, independent scientific parity, Linux build, parallel CPU and bounded-memory measurements. Qualify CUDA/ROCm and distributed execution by workload; do not close this gate on documentation or Python-only tests.
- [ ] **Constants and configuration gate**: Audit all physical literals and consume versioned GW-Constants where applicable; retain explicit configuration, reference fixtures and historical parameter sets; test unit and binary64 parity.

- [x] Replace audited production physical literals with GW-Constants 9fe32be; unchanged nominal model choices and independent test values. Verify remaining literals as model inputs or dedicated reference cases.

- [x] **Native sky-kernel bounded qualification**: Independent Rust CPU-parallel angular covariance with PyO3 adapter; analytic one-link result, worker determinism and Python reference parity passed CI. The [manual CReMA pilot](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52419218952) passed: 4 epochs, 16 frequencies, 24x48 angular nodes, max relative AET matrix error 1.07e-12, bitwise identical 1/4-worker output. See [directional qualification](docs/DIRECTIONAL_RESPONSE_VALIDATION.md).
- [ ] **Native production scaling and remaining kernels**: Port retarded orbit/path preparation and arbitrary sampled broadband strain; qualify dense grids, per-channel near-null precision, memory scaling, CUDA/ROCm and distributed execution. The bounded angular pilot alone does not close the native production gate.

- [x] **Native sampled Michelson (bounded parity)**: Rust tabulated Hermite delays, noncommutative chains, centered interpolation and sample-parallel phase/fractional-frequency X/Y/Z for TDI-1/TDI-2; Python oracle retained. CI and [CReMA pilot 52422371296](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52422371296) passed; max absolute TDI-2 fractional-frequency difference 2.14e-28 and bit-identical one/four-worker output. Direct orbit propagation and arbitrary broadband strain remain separate.

- [x] **Native geometric orbit and broadband checkpoint**: Independent degree-seven confluent Newton Hermite state interpolation, retarded Euclidean light-cone solve, implicit delay derivative, sampled strain secants and direct link/XYZ broadband response in Rust. Explicit PyO3 geometry and strain owners, CPU sample parallelism and bounded path state. Require native CI, independent polynomial/affine and harmonic tests, six-link CReMA state/delay and broadband comparisons at measured tolerances. Relativistic SSB, full angular native geometry integration, dense orbit validation and physical stochastic injections remain separate.

Evidence: [ESA CReMA 2.0 run 52473195452](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52473195452) and [directional qualification](docs/DIRECTIONAL_RESPONSE_VALIDATION.md). Geometric native parity only; full relativistic and astrophysical qualification remains open.

- [x] **TDI-04.1d / LISA-Noise LN-04.3**: Requalify the static and CReMA moving secondary-noise experiments using the pinned standalone Rust LISA-Noise kernel and unchanged seeded primitive draws. Compare native/reference driver PSDs, frozen CSDs and same-seed AET time series/empirical CSD; keep the noise and geometry models separately identified. Record both ordinary CI and the pinned ESA workflow results.

Evidence: [normal CI 52479094650](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52479094650) and [ESA reference 52479094671](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52479094671) passed. Same-seed AET maximum relative RMS discrepancy 5.004e-16; empirical CSD maximum auto-scaled L2 difference 3.017e-16. This is native secondary spectral integration, not the full instrument or SGWB qualification.

### Independent stochastic sky realization qualification

- [x] **TDI-04.1c.1**: Native bounded frozen sky transfer and independent weighted strain rFFT draws, with explicit coordinate origin, two polarization/sky weight convention, seed hierarchy and exact same-realization worker determinism. Compare complex AET CSD on a full latent grid to the independent angular covariance.
- [x] **TDI-04.1c.2**: Native cached path evaluation of moving broadband sky strain with validated retarded support and one direction in memory. Compare the same latent draws to a frozen response and an exact finite-window expected CSD on a short ESA CReMA segment; retain real negative-frequency leakage, Parseval and finite ensemble errors. Require ordinary/native CI and ESA workflow.
Evidence: [normal CI 52485596910](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52485596910) and [ESA CReMA run 52485596963](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52485596963) passed. See [measurements and limitations](docs/STOCHASTIC_SKY_VALIDATION.md). These are bounded ensembles; the parent TDI-04.1c remains open.

- [ ] **TDI-04.1c.3**: Qualify more orbital epochs, quadrature and latent-duration/cadence convergence, motion-induced band changes, longer independent segments and measured bounded memory. Extract the finite-window expectation oracle into the shared GW-Core signal-processing contract. No overlapping-window independent likelihood assumption.
- [ ] **TDI-04.1e**: Compose calibrated independent SGWB-only, secondary-noise-only and mixed observations with the same observation axis and per-component manifests. Quantify finite-record cross terms and time-local covariance limits before adding DWD/EMRI foreground realizations.

- [x] **TDI-04.1f.1**: Qualify the Rust finite sampled Michelson link-to-XYZ/AET operator with explicit centered-stencil prehistory and lookahead, and exact finite Fourier covariance/NLL through GW-Core on the bounded affine fixture. Both native kernels, independent affine path and polynomial interpolation oracle, static transfer convergence and all cross-segment entries passed. [CI 52600640166](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52600640166): 11 Rust and 58 native integration tests, 4 s cadence, maximum absolute moving sample error 1.91e-14 (unit-scale inputs), 36-coordinate normalized covariance error 2.74e-15, NLL error 2.27e-13. Static absolute transfer error over f/fs=0.005..0.1: 6.16e-3 (degree 3), 2.50e-9 (degree 15), 1.90e-15 (degree 31). See [scope and limitations](docs/COMPILED_RESPONSE_VALIDATION.md).
- [x] **TDI-04.1f.2a**: Qualify native composition of independent OMS and TM primitives with differentiated noncommuting TDI paths, including opposite-link shared TM drivers, static transfer and finite covariance. Run the four-epoch CReMA secondary covariance pilot with explicit physical PSD band, dense and continuous-frequency reference, quadrature and near-null diagnostics. The low-band and discrete covariance gates are separate from the full-band continuum discrepancy. [Normal CI 52615520437](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52615520437): 12 Rust and 61 integration tests passed. [ESA CI 52615520415](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52615520415): four epochs, 36 coordinates, maximum native-vs-dense scaled covariance error 2.39e-15, NLL error 6.82e-13, composed light-time error 9.31e-13 s. Low-band (<=16 mHz) degree-31 continuum covariance error 2.43e-12; full-band 1..80 mHz scaled covariance error 0.390..0.396. This large near-Nyquist discretization discrepancy is a physical-accuracy blocker, not solver roundoff. See [measurements](docs/results/finite-secondary-covariance-crema.json).
- [ ] **TDI-04.1f.2b**: Remove the near-Nyquist interpolation limitation for broadband physical likelihoods through a qualified native spectral-mode or resampling operator; verify calibrated multicomponent and full topology noise, wider near-null bands and block/sparse scaling. The parent TDI-04.1 and production scaling gates remain open.
  - Completed and merged: native direct spectral projection and four-epoch CReMA reduced-secondary 1..80 mHz qualification. [PR #20](https://github.com/guillaumeboileaupro/LISA-TDI/pull/20), [normal CI 52658761794](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52658761794), [ESA CI 52658761764](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52658761764). 13 Rust and 63 integration tests passed. Maximum full-band covariance error 7.92e-14 (sampled degree 31 control 0.39618), NLL error 6.82e-13, OMS/TM additivity 2.10e-16, low and upper-band scaled errors 2.43e-12 and 4.33e-12. [Measured results](docs/results/direct-secondary-spectral-crema.json). The same task remains open for its existing full noise topology, multicomponent and block/sparse scaling criteria; no new task is substituted.
  - Completed and merged: exact rectangular native spectral covariance blocks, with global retarded phases, immutable observation identities and bounded numeric buffers. [PR #22](https://github.com/guillaumeboileaupro/LISA-TDI/pull/22), [normal CI 52746795674](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52746795674), [ESA CI 52746795716](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52746795716). 14 Rust and 65 integration tests passed; all four CReMA matrices reconstructed bit-identically from rectangular tiles under a 1,100,000-byte numeric budget. A separate 12,000-coordinate, 1,000-segment affine fixture accepts a distant 24 x 36 tile under a 200,000-byte numeric budget which rejects dense construction; independent oracle scaled error 5.980e-13. [Measured results](docs/results/direct-secondary-spectral-blocks-crema.json). Exact tiling is qualified, not sparse truncation, distributed execution or a block factorization/likelihood. The full calibrated multicomponent and full topology noise, wider near-null bands and remaining block/sparse scaling criteria stay open.
  - Completed and merged: complex integrated primitive CSD factors in the same reduced twelve-driver OMS/TM topology, preserving calibrated illustrative auto spectra and controlled complex cross correlations. [PR #24](https://github.com/guillaumeboileaupro/LISA-TDI/pull/24), [normal CI 52751915377](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52751915377), [ESA CI 52751915387](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52751915387). 15 Rust and 67 integration tests passed; maximum affine scaled covariance error 6.29e-15, NLL error 2.274e-13. Four CReMA epochs, 4096 nodes over 1..80 mHz: maximum covariance error 8.082e-14, NLL error 4.547e-13, residual/shared additivity 2.166e-16, auto-power error 5.551e-16, exact rectangular reconstruction. Incorrect CSD conjugation gives 0.191..0.195 scaled error; 2048/4096-node difference up to 4.913e-7. [Recorded results](docs/results/correlated-secondary-spectral-crema.json). This qualifies the propagation of synthetic complex primitive correlations, NOT calibrated mission coherence, complete split measurement topology, wider near-null bands or distributed/block-sparse likelihood factorization; the original task remains open.
  - Completed upstream carrier prerequisite (not yet a TDI integration): [LISA-Noise PR #10](https://github.com/guillaumeboileaupro/LISA-Noise/pull/10), commit `286ce9f6d9a032b246ca610647e42f9b5ca1ca33`, qualifies the DDPC receiver-first 18 SCI/REF/TMI carrier rows and 39 primitives, including shared spacecraft clocks, signed gains and local carrier ratios. [Native CI](https://github.com/guillaumeboileaupro/LISA-Noise/actions/runs/52755493985), [LISA Instrument 2.3.0 CI](https://github.com/guillaumeboileaupro/LISA-Noise/actions/runs/52755493919): 4 Rust/26 integration tests; complex CSD error 4.141e-16, reduced xi limit exactly 0, static TPS carrier maximum error 1.818e-16 (nominal-frequency-only TMI control 5.225e-9). Clock gain parity is synthetic; reference clocks/filtering disabled. Next within this task: compose the upstream graph with retarded xi/eta in the native spectral path, explicitly reversing receiver-first MOSA labels into sender-first links. Do not repin the production consumer before its integration and moving-geometry qualification. Sideband/ranging, physical full-topology calibration, wider near-null bands and block/sparse factorization stay open.
