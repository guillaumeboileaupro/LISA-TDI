# Finite moving Michelson response

## Discretized model

For reception sample t, the existing ordered TDI beam prefix determines the
retarded offset and the derivative of the retarded time. The Rust compiler
accumulates the signed derivative times the centered Lagrange weights into
H[time, tap, output, directed link]. The link order is 12, 21, 13, 31, 23, 32.
AET uses the existing orthonormal XYZ convention. The physical delay is
the encoded nonnegative tap index minus the declared lookahead. Samples are
on the original reception time grid; the input includes exact prehistory
and posthistory. No wrapping, padding or stationary approximation of H.

The native GW-Core covariance consumes these taps plus stationary real
six-link lag covariances R[h,a,b] = E[x_a(t)x_b(t+h)]. It accounts for the
actual window, detrending, real Fourier coordinates, segment overlap and
cross-channel terms, and evaluates the finite real Gaussian likelihood.
The projection is exact for this discrete model, not an exact continuous
interpolation or a complete physical LISA noise or sky model.

## Qualification criteria

- Affine directed light times at 4 s cadence, off-grid stencils, both
  generations and bases. Independent direct polynomial weights and
  explicit path order; compare to the existing sampled Python oracle.
- Full overlapping-window covariance and NLL compared against an explicitly
  formed dense affine operator and correlated AR(1) link lag model.
- Static nonreciprocal exact Fourier transfer, absolute complex error on
  f/fs = 0.005..0.1, degree 3, 15, 31; this is a limited band, not a
  guarantee at Nyquist or at arbitrary near-null frequencies.
- Reject unsupported units/epochs and insufficient work or numeric buffers.

The compiler is serial and allocates a dense time-by-tap map. The binding
bounds the plan and its packed copy; the caller owns the delay table and
its conversion to native vectors is outside that numeric buffer budget.
The downstream covariance uses a separate work and memory budget. Large
observations require block/sparse or matrix-free scaling studies. Physical
ESA CReMA multi-epoch covariance, test-mass/laser/clock topology, and
calibrated stochastic sky models are not qualified by this fixture.

## Primitive secondary noise on moving geometry

The reduced secondary measurement is the existing LISA-Noise model,
in sender-receiver order:

    eta_i(t) = OMS_i(t) + TM_i(t) + (1 - dot_tau_i(t)) TM_reverse(i)(t - tau_i(t)).

The compiler accepts twelve latent fractional-frequency processes
(OMS_12, OMS_21, OMS_13, OMS_31, OMS_23, OMS_32, followed by the same
six TM labels). A reverse term uses the same primitive driver as the direct
term in the opposite link. The complete retarded prefix is differentiated
before its single final interpolation. No stationary assumption is made
about the already propagated links. This is not a full laser, optical-bench,
clock, test-mass topology, or complete mission instrument model.

The automated primitive test uses affine, independently composed paths,
direct product Lagrange weights, independent AR(1) drivers and static
complex transfer (W[I, I + D R]) (where the bracket denotes the two
input blocks and R exchanges opposite links). It qualifies both generations,
both bases, absolute transfer errors and every entry of the finite
covariance. Equal-arm integer-grid tests verify that opposite links share
the same driver at the additional sample lag.

The ESA pilot uses checksum-pinned CReMA 2.0 OEM files, native geometry,
pinned native LISA-Noise driver spectra and native TDI/covariance. The
unequal illustrative Hartwig-model levels are not measured noise. For each
of four orbital phases, 16 samples at 0.16 Hz, Hann windows of 8 samples
with 4-sample overlap and real coordinates for bins 1 and 3 exercise a
36-dimensional observation. Compare the native composed delays to the
independent geometric model and its derivatives, not a frozen orbit.
The PSD integral is one-sided, with 4096 midpoint nodes over 0.001..0.08 Hz;
compare against 2048 nodes. This explicitly chosen finite band is a
qualification fixture, not a global instrument spectrum.

A separate continuous-frequency oracle computes the same physical
finite-window covariance including leakage, without sampled interpolation.
Report degree 15/31 errors on both the full model band and f <= 0.016 Hz,
including per-channel absolute/scaled complex transfer errors. The full-band
difference near Nyquist is a discretization error, not a native covariance
solver error; it is **not** accepted as a continuous-frequency accuracy
qualification. The low-band comparison projects identical quadrature modes
without numerical jitter in a nearly singular oversampled latent covariance.
It does not imply that the full-band finite likelihood is physically accurate.
The smaller independent dense matrix remains a qualification oracle and is
not the production scaling strategy. Longer observations, channel null
precision beyond the measured band, full noise topology, exact spectral-mode
projection or an explicitly qualified resampling strategy remain open.

### Recorded ESA results

[Normal CI 52615520437](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52615520437) passed 12 Rust and 61 integration tests. [ESA CI 52615520415](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52615520415) passed all existing reference checks and the new four-epoch pilot. The [full machine-readable measurements](results/finite-secondary-covariance-crema.json) preserve per-epoch and per-channel errors.

| Maximum over four epochs | Degree 15 | Degree 31 |
|---|---:|---:|
| Native vs. independent discrete covariance (scaled) | 2.39e-15 | 2.26e-15 |
| Low-band covariance vs. continuous oracle (<=16 mHz, scaled) | 9.58e-10 | 2.43e-12 |
| Full-band covariance vs. continuous oracle (1..80 mHz, scaled) | 0.44535 | 0.39618 |
| Native compile + covariance time (s, bounded fixture) | 0.0256 | 0.0504 |
| Native plan + lag + result numeric buffers (bytes) | 171648 | 263808 |

Across both degrees, maximum NLL absolute difference was 6.83e-13; maximum composed light-time and Jacobian differences were 9.31e-13 s and 8.32e-14. The complete reference pilot took 11.91 s with peak process RSS 104860 KiB (includes NumPy reference, not a pure native memory measurement). The largest 2048-to-4096-node continuous quadrature difference was 6.50e-7 (scaled). This is separate from the native/discrete comparison and from the physical interpolation error. The large full-band discrepancy explicitly blocks using this sampled response as a broadband continuous covariance model; TDI-04.1f.2b remains open.

### Direct spectral projection (TDI-04.1f.2b)

For independent real primitive drivers, supply increasing positive quadrature
nodes no higher than Nyquist and integrated one-sided weights
(w_{fa}=S_a(f)\Delta f) in fractional-frequency squared. The shared retarded
term visitor emits the full composed delay and signed Jacobian before any
sampled stencil. Evaluate each weighted complex harmonic at the physical
retarded argument, rotate XYZ to AET, and project real and imaginary parts
with the same pinned GW-Rust finite observation Fourier operator. The
covariance is the sum of the real Gram products of these complex
coefficients. The common phase at the first reception time cancels from
the covariance. No interpolation, latent Toeplitz inversion, periodic wrap,
artificial diagonal jitter or stationary output approximation is used.

The model is exact for the declared finite quadrature measure; PSD integration
convergence is a separate qualification. The existing sampled and direct
likelihoods remain distinct: the direct model accepts only matching
TimeVaryingFourierObservation metadata and uses the existing native real
Gaussian NLL. Singular coordinate selections are rejected at NLL. Components
can be zero and OMS/TM add by independent covariance; this is the reduced
secondary topology, not a complete laser/clock/bench or arbitrary correlated
driver model. The caller must model the admitted band and anti-aliasing.

The native calculation caches only retarded terms and one frequency's
complex response at a time; compensated accumulation is dense in the
selected real coordinate dimension. Input nodes/weights, path storage,
projection scratch, dense output and packing have explicit numeric budgets;
Python list-object overhead and caller-owned arrays are outside that budget.
No full frequency-by-time-by-channel tensor is retained. The bound is
linear in used samples and quadratic in selected coefficient dimension,
excluding spectral inputs. It does not claim subquadratic exact covariance
or scalable long-duration inference. The CReMA pilot compares the full
1..80 mHz covariance, OMS/TM additivity, 2048/4096-node quadrature,
and separate low and upper-band channel diagonals to the independent
continuum oracle. The previous interpolation result is retained unchanged
as a control.

#### Recorded direct-mode results

[PR #20](https://github.com/guillaumeboileaupro/LISA-TDI/pull/20), [ordinary/native CI 52658761794](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52658761794) and [ESA CI 52658761764](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52658761764) passed. 13 Rust and 63 Python integration tests; all four ESA days 0, 91, 182, 273. See [measurements](results/direct-secondary-spectral-crema.json).

| Maximum over four days, same 36 real coordinates and 4096 quadrature nodes | Result |
|---|---:|
| Interpolated degree-31 full-band scaled covariance error (control) | 0.39618 |
| Direct full-band scaled covariance error | 7.92e-14 |
| Direct joint NLL absolute difference | 6.82e-13 |
| Independent OMS plus TM additivity (scaled) | 2.10e-16 |
| Direct low-band scaled covariance error (1..16 mHz) | 2.43e-12 |
| Direct upper-band scaled covariance error (64..80 mHz) | 4.33e-12 |
| Difference between 2048 and 4096 nodes (scaled) | 6.50e-7 |
| Direct full-band calculation time per epoch | 0.330..0.332 s |

The full reference pilot took 18.03 s and 106456 KiB peak RSS, including Python oracles, not an isolated native memory benchmark. The direct computation removes the sampled interpolation bias for this quadrature measure. Geometry and integration errors remain distinct from floating-point covariance error. The reduced OMS/TM topology and bounded observation are not a full calibrated mission-noise model or a scalable long-record likelihood. TDI-04.1f.2b is retained with its original acceptance criteria; full noise topology and block/sparse scaling are not marked done.

#### Exact rectangular segment blocks

The public native block API accepts two contiguous segment ranges
(first segment, segment count) on the same global observation. Each side
evaluates only its own sample support and uses the original global sample
index in every retarded path and harmonic phase. This preserves even
widely separated cross-covariances. The finite window basis and coordinate
order are those of the existing pinned GW-Rust projector. Identical
diagonal intervals use compensated upper-triangle accumulation and mirror
the result; rectangular intervals compute every cross entry.

Each tile carries the full observation and the model, measure, driver,
frequency, weight and response identities. The row/column slices specify
where it belongs; incompatible identities must not be assembled. Its
covariance is immutable and it deliberately has no standalone NLL. An
exact long-record likelihood cannot discard off-diagonal correlations.

Numeric budgets account for cached paths, per-side harmonic and projection
scratch, output and correction matrices, and native numeric input/packing.
For fixed window and tile sizes these buffers do not grow with the number
of unselected observation segments. This is a bounded-memory covariance
construction and a building block for distributed execution, not a
subquadratic exact full-matrix algorithm or block Cholesky solver. No
sparsity approximation is assumed. The reference qualification reconstructs
the complete covariance from unequal rectangular tiles at every CReMA
epoch, and separately compares distant windows on a 1000-segment affine
record under a budget rejecting its dense covariance. Native computation
does not materialize the full matrix or the intervening sample support
for a tile.

#### Recorded exact block qualification

[PR #22](https://github.com/guillaumeboileaupro/LISA-TDI/pull/22), [ordinary/native CI 52746795674](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52746795674) and [ESA CI 52746795716](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52746795716) passed (14 Rust tests and 65 integration tests). [Machine-readable measurements](results/direct-secondary-spectral-blocks-crema.json) preserve the pilot output and the distant-block fixture log measurements.

| Qualification | Measured result |
|---|---:|
| CReMA epochs | 0, 91, 182, 273 days |
| Maximum covariance reconstruction error | 0 (bit-identical) |
| Block assembly time per epoch | 0.607..0.610 s |
| Largest tile output | 4,608 bytes |
| CReMA numeric budget | 1,100,000 bytes |
| Distant affine fixture observation | 1,000 segments, 12,000 real coordinates |
| Distant rectangular tile | 24 x 36 |
| Distant tile output | 6,912 bytes |
| Distant fixture numeric budget | 200,000 bytes |
| Dense output alone (rejected) | 1,152,000,000 bytes |
| Distant fixture scaled error against independent oracle | 5.980e-13 |
| Distant tile compute time | 0.000875 s |

The complete four-epoch pilot took 24.13 s with 106,244 KiB peak RSS, including Python oracles and other qualification work. Numeric budgets are not process RSS bounds. Timing is runner-specific. The exact tile construction neither supplies a distributed scheduler implementation nor a scalable block factorization; it preserves all cross-correlations. Full calibrated multicomponent and full topology noise, wider near-null bands and the remaining block/sparse scaling gates are unchanged within TDI-04.1f.2b.


#### Complex primitive spectral factors (reduced measurement topology)

The correlated path retains the same twelve (OMS_ij, TM_ij) primitive
rows in `SECONDARY_CHANNELS` sender-receiver order and the same exact
geometry and finite-window coordinate semantics. The caller supplies
a complex rectangular factor B(f), with shape (frequency, primitive,
independent mode). Its product B B^H is the one-sided primitive spectral
matrix integrated over the node's quadrature weight, in fractional-frequency
squared. Factors have fractional-frequency amplitude units. No automatic
CSD regularization, Cholesky factorization, change of physical units,
factor-rank inference or numerical eigenvalue clipping is performed.

For the positive-time convention exp(+i 2 pi f t), the finite real
covariance is the sum over admitted nodes of Re[(H B)(H B)^H], where H
is the complex retarded Fourier response including the finite window and
the real coordinate ordering. Independent unit-variance real and imaginary
quadratures give this normalization without an additional factor of two.
Both dense and rectangular native paths mix one frequency at a time.
The additional scratch is linear in tile-coordinate count times the
explicit number of factor columns. Numeric input/decoded buffers, packing,
path caches, mixing buffers and two output matrices are charged to the
explicit budget; caller-owned arrays and Python object overhead are not
process RSS bounds. Factor hashes include the representation and column
count, so even algebraically equivalent but differently factored measures
have distinct provenance. All original independent-weight APIs are retained.

The affine test uses non-identical diagonal levels plus complex shared
coherence and independently contracts the full Hermitian CSD with explicit
affine retarded paths. It checks TDI-1/TDI-2, XYZ/AET, wrong-phase
conjugation, rectangular block identity, column-phase invariance, the
independent diagonal limit, rank-deficient and zero factors, strict
likelihood, and invalid input/budget rejection.

The CReMA pilot retains the original unequal illustrative Hartwig-model
auto spectra obtained from pinned LISA-Noise, and adds a synthetic
frequency-dependent shared mode preserving those auto spectra. Independent
residual and shared contributions, full analytic CSD contraction,
incorrect-conjugation control, low/upper band covariance, full joint NLL,
2048/4096-node quadrature and exact tile assembly are compared at the four
existing mission epochs. Correlations are controlled synthetic inputs,
not measured or calibrated LISA primitive coherence. The complete split
inter-spacecraft/reference/test-mass measurement model, laser/clock/ranging
drivers, wider near-null bands and block/sparse factorization remain open
within the original TDI-04.1f.2b task.


#### Recorded complex primitive-factor qualification

[PR #24](https://github.com/guillaumeboileaupro/LISA-TDI/pull/24),
[ordinary/native CI 52751915377](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52751915377)
and [ESA CI 52751915387](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52751915387)
passed: 15 Rust and 67 integration tests. See [measurements](results/correlated-secondary-spectral-crema.json).

| Independent affine full-CSD comparison | Maximum scaled error |
|---|---:|
| TDI-1 XYZ | 5.335e-15 |
| TDI-1 AET | 4.606e-15 |
| TDI-2 XYZ | 6.290e-15 |
| TDI-2 AET | 5.080e-15 |
| Affine joint NLL absolute difference | 2.274e-13 |

| CReMA over days 0, 91, 182, 273 (4096 midpoint nodes, 36 coordinates) | Result |
|---|---:|
| Maximum full-band scaled covariance error | 8.082e-14 |
| Incorrect CSD conjugation control (range) | 0.19138..0.19464 |
| Maximum preserved-auto-power relative error | 5.551e-16 |
| Maximum residual/shared additivity error | 2.166e-16 |
| Maximum 2048/4096-node scaled quadrature difference | 4.913e-7 |
| Maximum joint NLL absolute difference | 4.547e-13 |
| Maximum low-band scaled error (1..16 mHz) | 2.657e-12 |
| Maximum upper-band scaled error (64..80 mHz) | 4.210e-12 |
| Exact rectangular tile reconstruction | 0 (bit-identical) |
| Dense calculation time per epoch | 0.235..0.269 s |
| Block reconstruction time per epoch | 0.531..0.546 s |
| Complex factor input (4096 x 12 x 13) | 10,223,616 bytes |
| Dense / block numeric budgets | 64,000,000 / 40,000,000 bytes |

Complete pilot elapsed time 24.58 s and peak RSS 138,400 KiB include
both independent and correlated calculations and Python oracles, not an
isolated native memory measurement. The illustrative calibrated autos
and synthetic shared complex factor are distinct from in-flight coherence
or a complete split OMS/TM/laser/clock/ranging instrument topology. The
existing TDI-04.1f.2b full topology, wider near-null and remaining
block/sparse scaling criteria are preserved, not closed.


#### Upstream carrier topology checkpoint (integration pending)

[LISA-Noise PR #10](https://github.com/guillaumeboileaupro/LISA-Noise/pull/10)
(commit `286ce9f6d9a032b246ca610647e42f9b5ca1ca33`) implements a native
18-row SCI/REF/TMI carrier graph over 39 explicitly labelled primitives.
It uses DDPC receiver-first MOSAs: link sender j to receiver i maps
to MOSA ij. The graph exposes the remote laser's primitive and reception
identity, local mean carrier frequency ratios for TM conversion, signed
receiving clock gains, shared local backlink and separate OMS families.
The noise layer owns local measurements only; TDI must compose
differentiated noncommuting delays and xi/eta, not replace these with
independent virtual-link PSDs.

The [native CI](https://github.com/guillaumeboileaupro/LISA-Noise/actions/runs/52755493985)
and [LISA Instrument 2.3.0 CI](https://github.com/guillaumeboileaupro/LISA-Noise/actions/runs/52755493919)
passed (4 Rust and 26 integration tests). Independent complex carrier CSD
error 4.141e-16, reduced xi limit 0, maximum static TPS carrier comparison
1.818e-16. The nominal-only TMI coefficient control gives 5.225e-9 and the
wrong test-mass sign control 0.3618. The carrier fixture disables clock
noise/filtering; clock gains were verified separately on synthetic
inputs. These are upstream carrier results, not results from the current
TDI kernel. The present production dependency remains unchanged until
native retarded carrier/xi/eta composition and moving-reference checks
are implemented and pass. The original TDI-04.1f.2b task is open.


#### Split SCI/REF/TMI carriers through retarded eta (TDI-04.1f.2b)

The spectral kernel now accepts any finite linear link measurement
(`LinkResponse`): local terms at reception, plus terms delayed by that
link's own differentiated light time. The reduced twelve-driver model is
one instance. `split_carrier.rs` compiles a second one from the pinned
LISA-Noise carrier graph (`286ce9f`), with 39 primitives in receiver-first
MOSA order. For link ji received on MOSA ij, k the third spacecraft and D
the differentiated delay of that link:

- xi_ij = SCI_ij + (REF_ij - TMI_ij)/2 + D (REF_ji - TMI_ji)/2
- eta_ij = xi_ij + D (REF_ji - REF_jk)/2 for ij in 12, 23, 31
- eta_ij = xi_ij + (REF_ik - REF_ij)/2 for ij in 13, 21, 32

Lasers 12, 23 and 31 remain. Coefficients of the same primitive at the same
epoch are combined before evaluating harmonics, so lasers 21, 13 and 32
vanish identically. MOSA/link label correspondence is checked in code. Real
integrated weights, complex rectangular factors and exact segment tiles are
supported by `split_carrier_model` and `split_carrier_block`.

Independent checks (`tests/test_split_carrier.py`) evaluate the literal
equations as nested functions of time on affine arms, without a sparse graph
or accumulated offsets. The CReMA pilot (`scripts/split_carrier_pilot.py`)
expands every measurement term separately on ESA orbits at days 0, 91, 182
and 273, with 4096 nodes over 1..80 mHz and 36 real coordinates.

| Local qualification | Maximum |
|---|---:|
| Affine full complex CSD, TDI-1/2, XYZ/AET (scaled) | 6.16e-15 |
| Affine, each non-laser primitive alone (peak-scaled) | 6.69e-15 |
| Affine, kept-laser amplitude error per unit laser | 1.61e-14 |
| CReMA independent covariance (scaled) | 4.33e-14 |
| CReMA against direct ephemeris geometry (scaled) | 1.24e-12 |
| CReMA correlated CSD without lasers (scaled) | 2.62e-15 |
| CReMA correlated CSD with lasers (scaled) | 1.40e-9 |
| CReMA conjugated CSD control (minimum) | 0.230 |
| CReMA 2048/4096-node difference (scaled) | 3.62e-7 |
| CReMA joint NLL absolute difference | 6.82e-13 |
| Tile reconstruction | 0 (bit-identical) |

[Measurements](results/split-carrier-spectral-crema.json). Merged
in [PR #27](https://github.com/guillaumeboileaupro/LISA-TDI/pull/27) with [normal CI 52769747320](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52769747320)
and [ESA CI 52769747163](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52769747163).

**Laser rounding.** A kept laser cancels in binary64 only to about 1e-14 of
its amplitude. A 40-digit evaluation showed the same error in the kernel and
in the NumPy oracle. It is quadratic and negligible for independent drivers,
but linear when lasers are correlated with weak drivers: hence 1.40e-9
instead of 2.62e-15. Phases are relative to the first reception sample, so
this rounding is expected to grow with observation length. It must be
measured before long records with laser terms are used.

**Noise budget at the illustrative levels.** Uncorrected clock noise supplies
96 to 99% of the largest diagonal terms in the selected 20 and 60 mHz bins;
residual laser noise stays below 3e-11. A clock correction from sideband
measurements is therefore required before this topology can serve a physical
likelihood; see the next section.

Levels, beatnotes and correlations are synthetic, not a mission calibration.
Calibration is constant in time, while real beatnotes drift with Doppler.
Ranging, laser locking and onboard filtering are absent. Wider
near-null bands and block/sparse factorization also remain open within
TDI-04.1f.2b.


#### Sideband clock correction along TDI paths (TDI-04.1f.2b)

`SidebandCalibration` selects a 57-primitive model using the LISA-Noise SCI
and REF sideband graph (`2177348`). With m the modulation over nominal optical frequency
and R_i = REF_SB_il - REF_il on the retained MOSA il of spacecraft i, the
differential clock measurement on link ji is

r_ij = (SCI_SB_ij - SCI_ij - [ji not retained] D R_j + [ij not retained] R_i)/m_ji,

which equals D q_j - q_i plus readout and retained-MOSA modulation noise.
For the delay A_m accumulated before step m of a beam, the clock at any later
node satisfies A_k q_node(k) = q_node(0) + sum over m<k of A_m r_m. Step m is
therefore weighted by minus the sum of all clock couplings still ahead of it.
The remaining q_node(0) has the same total coupling in both beams and cancels.
No delay commutator is neglected, so the cancellation is exact on moving arms
when beatnotes are constant and sideband gains equal m_ji - m_ij. The coupling
coefficients come from the same fixed beatnote calibration as eta.

`tests/test_clock_correction.py` checks random, deliberately inconsistent
calibrations against nested literal equations.

| Local qualification | Result |
|---|---:|
| Full complex CSD, 57 correlated primitives, TDI-1/2, XYZ/AET | 3.42e-15 |
| Clock rms per unit clock on affine moving arms, uncorrected | 0.346 |
| Same, corrected, consistent beatnotes | 2.65e-16 |
| Same, corrected, 1e-6 beatnote mismatch | 8.46e-7 |
| Reduced OMS/TM model against previous kernel | bit-identical |

CReMA budget over four epochs, relative to identical noise with perfect
clocks (largest diagonal of each channel; 20 and 60 mHz bins). Sideband
beatnotes use the Doppler rate of the first sample.

| Variance ratio | A | E | T |
|---|---:|---:|---:|
| Clock, uncorrected | 42.8 | 67.9 | 26.6 |
| Clock, corrected | < 1e-14 | < 1e-14 | < 1e-14 |
| Modulation noise after correction | 0.046 | 0.065 | 0.037 |
| Sideband readout after correction | 3.6e-4 | 8.5e-5 | 1.5e-4 |

The other noises change by up to 1.0%, because sideband differencing feeds
carrier readout back at the beatnote-to-modulation frequency ratio.
[Measurements](results/split-carrier-spectral-crema.json).

CI passed on [PR #28](https://github.com/guillaumeboileaupro/LISA-TDI/pull/28): [normal](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52774168822) and [ESA](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52774168917).
Beatnotes in this section are synthetic and constant; the next section adds
their drift. Ranging is perfect here, and modulation noise uses the LISA
Instrument 2.3.0 defaults, not a mission calibration.

#### Linear beatnote drift (TDI-04.1f.2b)

`BeatnoteDrift` adds gains(t) = gains + rates (t - reference_s) to the sideband
model. Each term uses the gains at the retarded epoch where it acts. The
correction either follows the drift (tracked) or keeps the reference gains
(frozen, a control case).

In TDI-2, both beams cross each arm at delays with the same sum, so a tracked
linear drift cancels exactly for static arms, equal or not. The remainder is
the drift times the arm-length change rate. TDI-1 has no such cancellation.

| Local qualification | Result |
|---|---:|
| Full complex CSD against nested equations, TDI-1/2, tracked and frozen | 3.40e-15 |
| Clock rms per unit clock, TDI-2, static unequal arms, tracked | 2.77e-16 |
| Same, affine moving arms | 9.59e-8 |
| Same, TDI-1, equal arms | 1.36e-4 |

The last three rows use synthetic drift rates far above the orbital ones.

CReMA budget, largest of four epochs, as clock variance over identical noise
with perfect clocks. Lasers are free-running: SCI beatnotes drift with the
derivative of the light-time rate, at most 0.93 Hz/s, and REF beatnotes are
constant. Age is the time between the reference gains and the first sample.

| Correction | Age | A | E | T |
|---|---|---:|---:|---:|
| Tracked | 1 hour to 10 days | < 1e-14 | < 1e-14 | < 1e-14 |
| Frozen | 1 hour | 9.8e-7 | 3.4e-6 | 1.0e-6 |
| Frozen | 1 day | 5.5e-4 | 1.9e-3 | 5.7e-4 |
| Frozen | 10 days | 0.055 | 0.19 | 0.057 |

CI passed on [PR #29](https://github.com/guillaumeboileaupro/LISA-TDI/pull/29): [normal](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52781908984) and [ESA](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52781908986).
The drift is linear even at 10 days,
where the true Doppler curves. Tracking assumes exact knowledge of the
beatnotes. Locked lasers and a frequency plan, which would change the drift
rates, are not modelled.

#### Near-null bands (TDI-04.1f.2b)

TDI-2 transfer has nulls near n/(4 L), about every 30 mHz, deepest for even n.
The kernel used to evaluate each path phase at its absolute time in the record.
Rounding then differed between paths, did not cancel, and grew with record
time. The kernel now sums paths on their own delays and applies the common
reception phase afterwards, reduced modulo one cycle with fused multiply-add.
Results change only at rounding level, so earlier covariances are no longer
bit-identical.

`scripts/near_null_pilot.py` compares both kernels with an independent
80-bit transfer on four CReMA epochs. Maximum errors three days into a record:

| Quantity | Previous kernel | Current kernel |
|---|---:|---:|
| Tone variance, seven nulls from 30 mHz to 0.96 Hz | 4.6e-8 | 6.5e-11 |
| Tone variance, 1 mHz | 3.3e-10 | 5.1e-13 |
| Tone variance, 0.1 mHz (T) | 4.6e-6 | 6.9e-8 |
| Covariance, five-bin bands | 1.6e-9 | 8.9e-12 |
| NLL, same bands | 7.8e-8 | 5.8e-11 |
| Laser variance at nulls 2 and 8 | 36% | 0.044% |

At the start of a record both kernels agree with the reference to 8.2e-10 at
nulls and 1.4e-7 at 0.1 mHz. That remaining error is binary64 cancellation.
[Measurements of the current kernel](results/near-null-bands-crema.json).

Bands use 4096 s Hann segments at 0.5 Hz, around nulls 2 and 8 and in bins
2..6 (0.5 to 1.5 mHz). They integrate neighbouring frequencies only: doubling
the reach changes null bands by up to 0.20% and the low band by up to 5.9%,
because T is so quiet there that distant leakage matters.

Two consequences for likelihoods with these settings:

- Do not use bin 1 with mean removal. Removing the mean of a Hann segment
  leaves an unwindowed term in the real coordinate of bin 1. At least 99.75%
  of its variance then comes from above bin 11.
- At exact null tones, residual laser noise can exceed secondary noise (ratio
  up to 7.7 on day 273, when the arms are nearly equal). This is the physical
  TDI-2 residual from arm motion at the illustrative levels, not rounding.

CI passed on [PR #30](https://github.com/guillaumeboileaupro/LISA-TDI/pull/30): [normal](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52793503092) and [ESA](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52793503218).
The oracle shares the tabulated delays,
so this tests arithmetic and not the ephemeris. Bands cover the reduced OMS/TM
model; for split carriers only laser tones are tested near nulls.

#### Block-banded likelihood (TDI-04.1f.2b)

`spectral_covariance_band` computes only the covariance blocks of segments at
most `bandwidth` apart, in parallel tiles. Its `factor` is a strict block
Cholesky factor, reusable for any number of observations through `nll`. Memory
and work grow linearly with the number of segments. It accepts the reduced and
split carrier topologies, real variances or complex factors.

Stored blocks equal the dense ones bit for bit, for any number of workers.
Farther blocks are treated as zero: this is an approximation, never repaired
or regularized. TDI-2 reaches about 66 s into the past, past the junction of
two half-overlapping segments, so bandwidth 1 is not positive definite and is
rejected in all tested cases. Bandwidth 2 is the smallest usable one.

`scripts/block_band_pilot.py` uses 512 s Hann segments with 50% overlap at
0.5 Hz. The table gives the standard deviation of the NLL error over data
drawn from the exact dense model, on the first CReMA epoch:

| Bins | Bandwidth | 16 segments (1.2 h) | 32 segments (2.3 h) |
|---|---:|---:|---:|
| 2..6 (4 to 12 mHz) | 2 | 6.7e-8 | 3.3e-7 |
| 2..6 | 8 | 2.4e-10 | 3.2e-9 |
| Around null 2 (60 mHz) | 2 | 1.7e-7 | 7.5e-7 |
| 2..6, spectrum cut at 0.1 mHz | 2 | 6.2e-5 | 3.3e-4 |
| 2..6, spectrum cut at 0.1 mHz | 8 | 4.3e-6 | 1.4e-4 |

**Do not cut the noise spectrum sharply at low frequency.** The first version of
this pilot stopped at 0.1 mHz. That edge correlates segments at any separation,
which a wider band removes only slowly, and it raised the error about 1000
times. The levels are now integrated down to 0 Hz, where TDI-2 suppresses them
smoothly. This extends them below the specified band of the instrument.

**The error still grows faster than record length**, by 4.4 to 5 per doubling
here. `SpectralSecondaryBandFactor.nll_difference` measures it at the actual
length: it draws data from a wider band and compares both likelihoods, at
linear cost. It cannot see correlations that the wider band also omits.
For one day, bandwidth 2 against 8, with 200 draws:

| Spectrum | Standard deviation | Mean |
|---|---:|---:|
| Integrated to 0 Hz | 4.3e-5 | -1.6e-6 |
| Cut at 0.1 mHz | 2.9e-3 or more | -1.3e-4 |

With the cut, bandwidth 8 is itself inaccurate, so 2.9e-3 is not the full error.

One day of data, 336 segments and 10,080 coordinates, with bandwidth 2 and 12
workers:

| Quantity | Result |
|---|---:|
| Band storage, against dense | 7.3 MB, 813 MB |
| Covariance | 47 s |
| Factorization | 0.04 s |
| One likelihood | 3 ms |
| NLL error against a separate NumPy block recursion | 7.0e-10 |

That last check validates the banded algebra, not the truncation.
[Measurements](results/block-band-likelihood-crema.json).

The spectral kernel is also about twice as fast, by reusing the phase of terms
that share a retarded epoch. The C library then selects another sine/cosine
routine, which can differ in the last bit.

CI passed on [PR #31](https://github.com/guillaumeboileaupro/LISA-TDI/pull/31): [normal](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52812572149) and [ESA](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52812572210).
Results without the cutoff passed CI on [PR #32](https://github.com/guillaumeboileaupro/LISA-TDI/pull/32): [normal](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52820311874) and [ESA](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52820311574).
The band covers selected bins
and illustrative levels. No distributed or accelerator version exists.

#### Block band of the full carrier model (TDI-04.1f.2b)

`scripts/full_model_band_pilot.py` repeats the test with all 57 primitives:
split carriers, sidebands and tracked Doppler drift. Standard deviation of the
NLL error in bins 2..6 on the first epoch, 32 segments being sampled against
bandwidth 12:

| Bandwidth | 8 segments | 16 segments | 32 segments (2.3 h) |
|---:|---:|---:|---:|
| 2 | 7.9e-4 | 4.7e-3 | 2.0e-2 |
| 4 | 2.5e-6 | 3.6e-5 | 2.0e-4 |
| 6 | 8.7e-9 | 2.0e-6 | 1.6e-5 |
| 8 | - | 1.8e-7 | 2.2e-6 |

This model needs a wider band than OMS/TM alone, because the f^(2/3) modulation
noise of LISA Instrument is not smooth at 0 Hz. With an f^2 control, bandwidth
2 gives 9.1e-9 for 8 segments. Around null 2, bandwidth 2 already gives 3.1e-8.
Use bandwidth 8 for a few hours. In a one-day trial, bandwidth 2 was rejected
as not positive definite; the width needed for one day is measured below.
[Measurements](results/full-model-band-crema.json).

The kernel is about 2.4 times faster on this model: contiguous projection and
accumulation, bit-identical, and merged path terms, which change results by at
most 2.2e-16 of the scaled covariance. CI passed on
[PR #33](https://github.com/guillaumeboileaupro/LISA-TDI/pull/33), [normal CI 52835927543](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52835927543), [ESA CI 52835927512](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52835927512).

#### Bandwidth for one day (TDI-04.1f.2b)

`scripts/day_band_pilot.py` freezes the arms at one epoch. The noise is then
stationary, and one row of blocks gives the whole one-day covariance. The run
takes about 95 s for four epochs, without computing the moving-arm covariance.

Standard deviation of the NLL error in bins 2..6, full 57-primitive model,
first epoch, 64 random probes (6 to 9% uncertainty):

| Bandwidth | 32 segments (2.3 h) | 168 segments (12 h) | 336 segments (1 day) |
|---:|---:|---:|---:|
| 2 | 2.4e-2 | 0.61 | not positive definite |
| 4 | 1.9e-4 | 6.3e-3 | 2.8e-2 |
| 6 | 1.5e-5 | 5.6e-4 | 2.5e-3 |
| 8 | 2.1e-6 | 9.5e-5 | 4.2e-4 |
| 12 | 1.1e-7 | 7.2e-6 | 3.3e-5 |
| 16 | 1.1e-8 | 1.1e-6 | 5.1e-6 |

**Bandwidth 8 is enough for one day** if an NLL error of 1e-3 is acceptable.
The three other epochs agree within the probe uncertainty.

Checks: the independent transfer agrees with the native kernel to 3.4e-14 on
four segments. For 8, 16 and 32 segments, the errors are within 23% of the
moving-arm ones for bandwidth 2, and within 12% for bandwidths 4 to 8. The
rejection of bandwidth 2 seen in the one-day moving-arm trial is reproduced.

Arm motion and beatnote drift over the day are not included. Errors near 5e-8
are the rounding floor of this calculation.
[Measurements](results/day-band-width-crema.json).

#### Ranging errors (TDI-04.1f.2b)

`RangingError` gives the processing wrong delays: bias + rate (t - reference_s)
for each directed link. The received light, in the SCI carrier and sideband,
keeps the true delay and Doppler factor. Every delay applied afterwards, in xi,
eta, TDI and the clock correction, uses the measured one. The laser phase then
no longer cancels, and the residual grows linearly with the error.

| Local qualification | Result |
|---|---:|
| Full complex CSD against nested equations, TDI-1/2, XYZ/AET, constant and drifting beatnotes | 5.2e-15 |
| Covariances without ranging error, against the previous kernel | bit-identical |
| Laser covariance on CReMA against uncombined equations, biases of 3 to 15 km | 1.1e-8 |
| Same, biases of 3 to 15 m (binary64 rounding of the laser cancellation) | 1.5e-5 |

`scripts/ranging_error_pilot.py` measures the residual on four CReMA epochs,
for one 400 s segment and seven bins from 5 to 60 mHz. Lasers run freely at
30 Hz/sqrt(Hz). Biases are independent between the six links, with equal rms.

| Quantity, relative to the other noise variance | Result |
|---|---:|
| Laser residual, perfect ranging | at most 6.4e-8 |
| Laser residual, 1 m rms | 1.4e-4 to 2.1e-4 |
| Bias rms that leaves 1% | 6.9 to 7.0 m |
| Clock residual, biases of 3 to 15 m | below 1e-11 |

The residual scales with the squared bias, so 10 m rms leaves about 2%. It is
nearly the same in A, E and T.

Limits: levels are illustrative and errors are deterministic. Random ranging
noise, locked lasers and onboard filters are treated in the next sections.
[Measurements](results/ranging-error-crema.json).

#### Laser locking (TDI-04.1f.2b)

`LaserLocking` ties each laser to a cavity, to the distant beam or to the
adjacent beam. A perfect loop cancels all fluctuations of the SCI (distant) or
REF (adjacent) beatnote. The locked laser then equals its source beam plus the
readout, backlink and clock noise of that row, taken from the LISA-Noise graph.
Light between spacecraft uses the true light time, never the measured one.
`LaserLocking.standard("N1-12")` builds the 36 combinations of the topologies
N1 to N6 and a primary laser.

The laser rows of locked MOSAs then mean loop residuals: zero them for perfect
loops.

| Local qualification | Result |
|---|---:|
| Full complex CSD against nested equations, five topologies, TDI-1/2, with ranging errors, with and without drift | 3.9e-15 |
| 36 topologies, static arms, exact delays: largest covariance change | 9.6e-16 |
| 36 topologies against LISA Instrument 2.3.0 definitions | identical |
| Covariances without locking, against the previous kernel | bit-identical |

`scripts/laser_locking_pilot.py` repeats the ranging study, first epoch, seven
bins from 5 to 60 mHz. It gives the bias rms per link that leaves laser noise at
1% of the other noise variance.

| Biases on the six links | Free lasers | Locked lasers |
|---|---:|---:|
| Independent, equal rms | 6.9 m | 6.9 m (36 topologies) |
| Worst combination | 5.1 m | 2.8 to 2.9 m (N1 to N6, primary 12) |

Locking does not matter for independent biases: the error of one link only
exposes the laser received on that link. It matters when biases are related,
because the six residuals then come from one laser and add coherently. With
locked lasers, the worst case is reached near 60 mHz, with equal biases in absolute value and
signs that depend on the topology. For N1-12, the three other epochs give the
same 6.9 m; the worst combination was computed on the first epoch only.

With exact delays, locking N1 to N6 changes the other noises by less than
2e-12 on CReMA orbits. With biases of 3 to 15 m and N1-12, the noise fed through
the loops adds less than 1e-7.

Limits: loops are perfect, and beatnotes keep the synthetic values of the free
case instead of a frequency plan. Noise levels are illustrative. The comparison
with LISA Instrument covers the topology definitions, not simulated data.
[Measurements](results/laser-locking-crema.json).

#### Onboard filtering (TDI-04.1f.2b)

`OnboardFilter` applies one FIR filter to every beatnote before TDI delays it.
Local light crosses the filter at frequency f, received light at f times its
Doppler factor. The two gains differ when arms move, so laser noise no longer
cancels exactly. The kernel multiplies each term by its own gain instead of
adding one term per coefficient. `advance_s` is the part of the group delay
removed from the time stamps.

| Local qualification | Result |
|---|---:|
| Full complex CSD against nested equations, alone and with ranging errors and locking | 7.5e-15 |
| Laser covariance on CReMA, against a sum over coefficients with their own light times | 3.2e-5 |
| Kaiser coefficients against LISA Instrument 2.3.0 | identical |
| Covariances without filter, against the previous kernel | bit-identical |

`scripts/onboard_filter_pilot.py` gives the laser noise left, relative to the
other filtered noise: largest value over A, E, T, seven bins from 5 to 60 mHz
and four CReMA epochs.

| Filter | Free lasers | N1-12 |
|---|---:|---:|
| None | 6.4e-8 | 1.3e-7 |
| Kaiser 240 dB, 1.1 to 2.9 Hz, delay removed | 6.4e-8 | 1.3e-7 |
| Same, 4.5 s group delay left in the time stamps | 4.6% | 16% |
| 1 s average, delay removed | 2.3e-6 | 5.8e-6 |
| 10 s average, delay removed | 4.1% | 11% |

**A filter that is flat in band adds no measurable laser noise once its group
delay is removed.** A delay left in the time stamps acts as a ranging error equal
to the arm speed times the delay. Laser noise reaches 1% for 2.1 to 4.0 s with
free lasers, and for 1.1 to 2.9 s with N1-12, depending on the epoch. The largest
arm speed at these epochs is 4.4 m/s.

Limits: only in-band effects are computed here; the next section adds the noise
folded by the telemetry sampling. All beatnotes share one filter, delays are taken
as linear over its length, and drifting beatnotes are refused.
[Measurements](results/onboard-filter-crema.json).

#### Noise folded by the telemetry sampling (TDI-04.1f.2b)

Sampling at 4 Hz moves noise near multiples of 4 Hz into the band. A mode seen
at f had the frequency f + 4k Hz on board: TDI delays act at f, but light time
and filter act at the true frequency. The received laser phase no longer matches
the local one, and TDI does not cancel folded laser noise at all.
`OnboardFilter(..., telemetry_hz=4., alias=k)` selects one folded band. Bands are
independent, so their covariances add.

| Local qualification | Result |
|---|---:|
| Full complex CSD against nested equations, three folded bands, one with ranging errors and locking | 4.8e-14 |
| Laser covariance on CReMA, band 4 Hz + f, against a sum over coefficients | 2.1e-12 |
| Received light sampled at 4 Hz, then interpolated, against the folding rule | below 1e-6 |
| Covariances without filter, against the previous kernel | bit-identical |

`scripts/aliasing_pilot.py` sums the bands 4 Hz + f, 4 Hz - f and 8 Hz - f, the
only ones below the 8 Hz Nyquist frequency of the LISA Instrument simulation.
Laser noise is white up to there, at 30 Hz/sqrt(Hz).

Attenuation needed near 4 Hz to keep folded laser noise at 1% of the other
noise variance, worst of four epochs, free lasers:

| Bin | 5 mHz | 10 mHz | 20 mHz | 60 mHz |
|---|---:|---:|---:|---:|
| Attenuation | 187 dB | 183 dB | 178 dB | 169 dB |

N1-12 needs at most 186 dB. Folded laser noise with Kaiser filters from 1.1 to
2.9 Hz, largest of all epochs and bins:

| Design attenuation | Attenuation within 80 mHz of 4 Hz | Free lasers | N1-12 |
|---:|---:|---:|---:|
| 120 dB | 127 dB | 4300 | 3900 |
| 160 dB | 164 dB | 5.4% | 5.8% |
| 180 dB | 185 dB | 1.6% | 1.4% |
| 200 dB | 203 dB | 1.3e-4 | 1.1e-4 |
| 240 dB (LISA Instrument default) | 242 dB | 2.3e-8 | 1.9e-8 |

**The default filter leaves a margin of about 55 dB.** The 160 dB filter does better
than its attenuation suggests because its gain has a zero close to 4 Hz.

Limits: noise levels are illustrative, and the need is highest at the lowest bin
studied, 5 mHz. Interpolation between telemetry samples is ideal. Only laser
noise is folded in this pilot. The real chain, with its successive filters and
rates, is not modelled.
[Measurements](results/aliasing-crema.json).

#### Random ranging noise (TDI-04.1f.2b)

A delay wrong by a random n(t) adds -d/dt [n(t) (D x)(t)] to first order: ranging
noise multiplies the delayed signal. No linear response to independent drivers
describes this, so `lisa_tdi.ranging_noise` gives the CSD of the product as a
separate, independent noise part. `ranging_laser_csd` convolves the ranging and
laser spectra. `ranging_beatnote_csd` covers constant beatnote offsets, for a
TDI that combines total beatnote frequencies. The product is not Gaussian, so a
Gaussian likelihood using this CSD is an approximation.

| Local qualification | Result |
|---|---:|
| Laser products against nested noisy delays, TDI-1/2, free, N1-12, N4-23 | 2.7e-5 (finite-difference limit) |
| Beatnote products against nested noisy delays, TDI-1/2 | below 1e-6 |
| Noise much slower than the band, against constant biases in the native kernel | below 1e-3 |
| Change when the node count doubles, CReMA pilot | at most 0.14% |

`scripts/ranging_noise_pilot.py` uses white ranging noise at 3 ns/sqrt(Hz), or
0.9 m/sqrt(Hz), the LISA Instrument 2.3.0 default. It extends to the 2 Hz
Nyquist frequency, or to a lower one after ideal smoothing. Ratio of ranging
times laser noise to the other noise variance, worst of four epochs, free
lasers:

| Ranging noise up to | rms | 5 mHz | 10 mHz | 30 mHz | 50 mHz | 60 mHz |
|---|---:|---:|---:|---:|---:|---:|
| 2 Hz | 1.27 m | 2.4% | 0.22% | 0.36% | 0.10% | 44% |
| 0.1 Hz | 0.28 m | 0.13% | 0.012% | 0.019% | 0.006% | 2.4% |
| 0.01 Hz | 0.09 m | 2.2e-5 | 2.6e-6 | 4.7e-6 | 2.2e-6 | 4.1e-4 |

**Fast ranging noise is worse than a constant bias of the same rms.** TDI
suppresses the residual of a bias near its transfer nulls and at low frequency,
like the other noises. Fast noise mixes laser noise from all frequencies and
fills these nulls. The null near 60 mHz sets the lowest limit: 0.19 m rms up to
2 Hz for 1%, against 6.9 m for biases. Lasers locked as N1-12 give the same
limit within 1%.

**TDI must not be applied to total beatnote frequencies with such ranging.** With
synthetic beatnotes up to 22 MHz, the same noise would exceed the other noise
variance by 7e7 to 7e8. Staying at 1% would take 3.4 micrometres/sqrt(Hz). This
term vanishes when a smooth trend is removed from each beatnote before TDI.

Limits: levels and beatnotes are illustrative, arms are frozen, links are
independent, and smoothing is an ideal cutoff. Products folded back by sampling
are left out, at most 1.5% of the result here. Products of ranging noise with
other noises, and with the clock correction, are not included.
[Measurements](results/ranging-noise-crema.json).

`lisa_tdi.native_ranging_noise.ranging_laser_csd_native` is the Rust form (TDI-06.7),
with its own recursion along the beams. It agrees with the Python reference within
1e-10 of the channel levels in the tests, TDI zeros and 0.1 mHz included, and within
4e-15 on the ESA orbits. Blocks of nodes and workers do not change any bit.

| Nodes, for 100 frequencies | Python | Rust, 1 worker | Rust, 4 workers | Memory added, Python | Rust |
|---:|---:|---:|---:|---:|---:|
| 4,000 | 0.28 s | 0.19 s | 0.10 s | 63 MiB | 53 MiB |
| 16,000 | 1.29 s | 0.78 s | 0.32 s | 239 MiB | 74 MiB |

Single runs, i7-10850H. Memory stays near the last value for more nodes, because nodes
are processed 4096 at a time. `ranging_beatnote_csd` stays in Python: it has no
convolution and takes about 1 ms.

#### Glitches (TDI-04.1f.2b)

A glitch is one event with a known shape, so it needs a waveform and not a
covariance. `lisa_tdi.deterministic.tdi_signal` takes a function of time for any
primitive of the carrier or sideband graph and returns XYZ or AET samples. It
follows the retarded paths of the covariance kernel, with the same clock
correction, ranging errors, locking and onboard filter. Functions are evaluated
at exact retarded times, without interpolation. Glitch shapes and their units
belong to LISA-Noise (`lisa_noise.glitches`).

| Local qualification | Result |
|---|---:|
| Each of the 57 primitives against nested equations, TDI-1/2, with ranging errors, N4-23 locking, beatnote drift or filter | at most 8.2e-14 |
| Step on one laser, static arms, exact ranging | below 1e-13 |
| Step on a test mass, before its onset | exactly 0 |

`scripts/glitch_pilot.py` sends one glitch at a time through the arms of four
CReMA epochs. Largest peak over the epochs, the six MOSAs and A, E, T, in
fractional frequency, for a rise of 1 s and a decay of 5 s, or 5 s and 50 s:

| Glitch | 1 s / 5 s | 5 s / 50 s |
|---|---:|---:|
| Test mass, 1 pm/s velocity change | 6.9e-21 | 2.2e-21 |
| SCI, REF or TMI readout, 1 pm jump | 4.3e-22 | 8.7e-23 |
| Laser, 1 MHz step, exact ranging | 2.3e-21 | 3.8e-22 |
| Laser, 1 MHz step, 1 m ranging errors | 1.5e-18 | 3.1e-19 |
| Laser, 1 MHz step, 1 m ranging errors, N1-12 | 4.0e-18 | 5.5e-19 |

Ranging errors and locking leave the test-mass and readout rows unchanged at the
printed precision. TDI removes a laser step only as well as the ranging allows.
The response is linear, so other amplitudes follow by scaling.

Limits: amplitudes and durations are illustrative, and no measured glitch
catalogue is used. There is no detection threshold, rate or effect on parameter
estimation here; the next section covers one segment. The pilot has no onboard
filter.
[Measurements](results/glitch-crema.json).

#### Glitch signal-to-noise ratio and bias (TDI-04.1f.2b)

`lisa_tdi.transient_bias` takes the Fourier coordinates h of a glitch and the
exact covariance C of the noise. The signal-to-noise ratio (SNR) is
sqrt(h C^-1 h). It also bounds the bias, in units of sigma, of any single
amplitude fitted in the same data. A Gaussian likelihood that ignores the glitch
shifts the noise levels by F^-1 (h C^-1 C_i C^-1 h)/2, which grows as the square
of the glitch amplitude.

| Local qualification | Result |
|---|---:|
| Joint noise-level shift against direct maximization of the averaged likelihood | 2e-3 (tolerance, small glitch) |
| Overall level against the closed form SNR^2/sqrt(2N) | 1e-9 (tolerance) |
| CReMA pilot, twice the frequency nodes, relative SNR change | below 1e-6 |
| CReMA pilot, half the cadence, relative SNR change | 0.2% in A and E, 3.8% with T |

`scripts/glitch_snr_pilot.py` puts one glitch in the middle of one 1000 s Hann
segment, 1 to 80 mHz, for two CReMA epochs. Two noise levels are fitted, test
mass and readout. Values for A and E, worst MOSA:

| Glitch, rise / decay | SNR per unit | Amplitude for SNR 8 | Amplitude for a 1 sigma level bias |
|---|---:|---:|---:|
| Test mass, 1 s / 5 s | 29 per pm/s | 0.27 pm/s | 0.078 pm/s |
| Test mass, 5 s / 50 s | 22 per pm/s | 0.36 pm/s | 0.095 pm/s |
| SCI readout, 1 s / 5 s | 0.37 per pm | 22 pm | 10 pm |
| SCI readout, 5 s / 50 s | 0.19 per pm | 42 pm | 14 pm |
| Laser, 1 s / 5 s, 1 m ranging errors | 1300 per MHz | 6.2 kHz | 2.8 kHz |
| Laser, 5 s / 50 s, 1 m ranging errors | 670 per MHz | 12 kHz | 4.0 kHz |

REF and TMI readouts are within 6% of SCI for the SNR.

**A glitch too weak to be detected can already bias the noise levels.** In one
segment, the 1 sigma shift is reached at an SNR of 2.3 for a fast test-mass
glitch. For a single glitch in more data of the same kind, the shift relative to
sigma falls as one over the square root of the number of segments.

**Exact ranging does not hide laser steps from T.** The arms still move, and the
small residual falls in T, whose modelled noise is very low below 5 mHz. A 1 MHz
step then has an SNR up to 220 with T, but 9 without it. Real low-frequency noise
in T is poorly known, so results without T are the safer ones.

Limits: noise levels and glitch shapes are illustrative. The SNR assumes a known
shape and arrival time, so a real search needs more. It depends on the segment:
1500 s instead of 1000 s changes it by 5% for test masses, by 0.5% for readouts
in A and E (34% with T), and by up to 47% for lasers with exact ranging in A and
E, or a factor 2.6 with T. Glitch rates and measured amplitudes are not included.
[Measurements](results/glitch-snr-crema.json).

#### Frequency plan (TDI-04.1f.2b)

`lisa_tdi.frequency_plan.FrequencyPlan` takes a laser locking and one constant
locking beatnote per locked laser. It gives the laser offsets and all SCI and REF
beatnotes along the orbit, Doppler shifts included, and the matching
`SidebandCalibration` with its linear drift. This replaces the synthetic
beatnotes of the earlier pilots.

| Local qualification | Result |
|---|---:|
| Locked beatnotes equal the plan, 36 configurations | 1e-7 relative (tolerance) |
| Round trip along each arm, 36 configurations | below 1e-3 Hz (tolerance) |
| Laser, SCI, REF and sideband beatnotes against LISA Instrument 2.3.0, six configurations, moving arms, no noise | at most 0.024 Hz, for beatnotes of 5 to 20 MHz |

The LISA Instrument comparison was a one-time local run and is not in CI.

`scripts/frequency_plan_pilot.py` requires every SCI and REF beatnote to stay
between 5 and 25 MHz. This band is an assumption. Linear programs look for
constant locking beatnotes, over 4.5 years of CReMA orbits from 2038-01-01.
Doppler shifts reach 9.0 MHz on one arm.

| Result over the 36 locking configurations | Value |
|---|---:|
| Configurations with a constant plan for the first year | 36 |
| Margin to the band edges in the first year | 2.3 to 4.0 MHz |
| Configurations with one constant plan for 4.5 years | 0 |
| Duration of the first plan | 716 to 977 days |
| Constant plans needed for 4.5 years | 6 or 7 |

Noise with the first-year plan of N1-12, four epochs, largest value from 5 to
60 mHz, relative to the noise without clock terms:

| Contribution | Synthetic beatnotes | Planned beatnotes |
|---|---:|---:|
| Clock noise left after correction | below 1e-11 | below 1e-11 |
| Noise added by the correction | 36% | 18% to 44% |
| Clock noise if beatnotes are one hour old | not computed | at most 1.3e-4 |
| Clock noise if beatnotes are one day old | not computed | 1.1% to 7.6% |

**Beatnotes must be refreshed more often than once a day.** They drift by up to
1.8 Hz/s, and the clock correction uses them as weights.

Limits: noise levels are illustrative. Sideband beatnotes and the spacing between
beatnotes are not constrained. Both ends of an arm are assumed to have opposite
beatnote signs, which holds whenever Doppler shifts are small; other choices could
lower the number of plans. Changing plan is not modelled. The linear programs
sample the orbit once a day.
[Measurements](results/frequency-plan-crema.json).
