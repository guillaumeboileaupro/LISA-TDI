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
