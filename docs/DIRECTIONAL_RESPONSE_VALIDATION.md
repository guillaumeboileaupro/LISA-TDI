# Directional response qualification - broadband and isotropic covariance

## Scope and reproducibility

Same SHA-256-pinned ESA CReMA 2.0 SUN/EME2000 states, TCB epoch 2038-01-01,
as [moving-arm qualification](MOVING_ARM_VALIDATION.md). Both external
and local models receive identical Cartesian position and directed
retarded geometric light-time functions. This isolates the response and
delay-chain implementations; it is not an independent orbit propagation,
SSB transformation, relativistic light-time or velocity-dependent GW
response qualification. Source coordinates passed to the DDPC reference
are treated as angles in the shared Cartesian axes, not astronomical
ICRS coordinates transformed to the OEM axes.

Python 3.12.16; NumPy 2.3.5 for the external pilot; lisagwresponse 4.0.0,
PyTDI 2.1.0, lisaconstants 2.0.2, Astropy 8.0.3 and SciPy 1.18.1.
The lisaconstants/Astropy compatibility warning concerns vacuum
permeability, which does not enter the evaluated response.

```bash
python -m pip install -r requirements-pilot.txt -e ".[spectral]"
OPENBLAS_NUM_THREADS=1 python scripts/directional_response_pilot.py /path/to/esa-orbits
python -m pip install -r requirements-reference.txt
OPENBLAS_NUM_THREADS=1 python scripts/external_response_pilot.py /path/to/esa-orbits
```

The manual workflow retrieves the exact three OEM inputs from the pinned
ESA Git commit. The scripts emit machine-readable per-case JSON and
assert numeric tolerances. The ordinary CI does not require the external
simulators or orbit downloads.

## External reference: independent link and TDI algorithms

Use the publicly released
[lisagwresponse](https://lisa-simulation.pages.in2p3.fr/gw-response/)
and [PyTDI](https://lisa-simulation.pages.in2p3.fr/pytdi/) implementations,
not copied local equations. DDPC receiver-first labels are reversed from
our sender-first labels. Both real quadratures of each polarization are
computed independently and combined into the complex response. PyTDI
builds its own sampled delay combinations with delay and measurement
interpolation orders 7 and 15 and the frequency weighting enabled.
The local reference evaluates analytic strain at exact retarded times
with a product of delay-rate Jacobians. Both use a common epoch and
shift_sun=never. 2,048 samples at 0.5 s cadence; the central 1,448 are
compared. Two sky directions, 11 frequency probes from 0.1 to 100 mHz
including the three nominal equal-arm TDI-2 transfer zeros, and both
Michelson generations. No division by a nominal analytic zero is used.

Observed maxima over 44 generation/direction/frequency cases:

| Metric | TDI-1 | TDI-2 |
| --- | ---: | ---: |
| Six links, per-link relative RMS | 1.11e-12 | 1.11e-12 |
| A, channel-relative RMS | 8.52e-12 | 1.20e-10 |
| E, channel-relative RMS | 2.24e-11 | 6.62e-10 |
| T, channel-relative RMS | 8.69e-10 | 3.83e-8 |
| Any channel RMS error / strongest channel RMS | 2.13e-12 | 1.23e-10 |
| Absolute fitted complex phase (rad) | 1.06e-11 | 6.88e-11 |

The fitted phase is the phase of the complex inner product over common
time support and both polarizations, not the maximum instantaneous
phase. The near-null T response amplifies relative limits; per-channel
norms relative to the strongest channel are emitted alongside errors.
Acceptance is link relative RMS <1e-9, channel RMS normalized to the
strongest channel <1e-6 and absolute fitted phase <1e-5 rad. The
tolerances allow interpolation and differing approximations to delay
rate products; the observed errors are much smaller. No claim is made
about exact-null phase, extreme collinearity in the external code, or
all possible sources and constellations. Runtime 15.14 s; peak RSS
151,344 KiB on the pilot host.

## Broadband strain

For a link, n is the unit retarded emitter-to-receiver direction,
k the GW propagation vector and tau the geometric light time.
Let q=t-k.r_receiver/c and delta=tau |n-k|^2/2. For polarization p,

    y = -tau/2 sum_p (n.e_p.n) [h_p(q)-h_p(q-delta)]/delta.

The quotient is the exact secant of a piecewise cubic Hermite
interpolant, with a derivative limit at delta=0. Near-coincident
endpoints are evaluated using polynomial coefficients; cross-knot
intervals are split to avoid subtractive cancellation. Derivatives
can be supplied or estimated with second-order finite differences.
The response returns per-link or per-channel validity; missing strain
support is NaN, and ephemeris extrapolation raises an error. No
anti-aliasing or oversampling is silently applied. The caller must
choose a grid appropriate to the waveform bandwidth and derivative
accuracy.

Tests compare exact cubic secants, a chirp against independent analytic
endpoint differences, a moving-arm 17-mode sum against analytic harmonic
TDI, and collinear and boundary cases.

Pilot: 32 modes, 2-90 mHz, two complex polarization amplitudes per mode,
seed 42, 512 TDI-2 samples on CReMA 2.0. Analytic strain derivatives
supplied. Relative time-domain RMS vs the direct harmonic sum:

| Strain cadence | X | Y | Z |
| --- | ---: | ---: | ---: |
| 1 s | 7.29e-5 | 1.18e-4 | 8.11e-5 |
| 0.5 s | 6.97e-6 | 8.16e-6 | 6.20e-6 |
| 0.25 s | 2.99e-7 | 2.42e-7 | 2.60e-7 |

This is a numerical interpolation validation, not an astrophysical
waveform model or an independent broadband simulator comparison.

## Full polarization-summed isotropic response

For total one-sided strain PSD S_h(f) summed over sky and both
polarizations, unpolarized isotropic power per polarization and
steradian is S_h/(8*pi). Define

    R_ij(t,f) = (1/(8*pi)) integral sum_p F_i^p F_j^{p*} dOmega.
    S_ij(t,f) = R_ij(t,f) S_h(f).

F includes retarded generation-specific path phase and fractional
frequency Jacobians. The global carrier and common sky-dependent
origin phase cancel exactly in F F^H. Frequency and angular chunks
bound intermediate memory; output is full complex XYZ covariance per
epoch and frequency. Form AET via the declared orthonormal basis.
This is a local-in-time model, not an exact Fourier covariance for
nonstationary orbital data.

Gauss-Legendre mu=cos(theta) and periodic azimuth weights sum to
4*pi. Tests compare explicit direction-by-direction harmonic sums,
polarization rotation, monopole/dipole/quadrupole moments, translation,
Hermiticity, positivity, nonzero T and the independent analytic
static equilateral long-wavelength result. For x=2*pi*f*tau, the
leading A/E auto-response is (18/5)x^4 in generation 1 and
(288/5)x^6 in generation 2 under the above normalization.

Four CReMA epochs (0,91,182,273 days), 16 log-spaced frequency bins
0.1-100 mHz, TDI-2. Compare against 48x96 solid-angle nodes:

| Quadrature | Max relative Frobenius | Max relative A auto | E auto | T auto |
| --- | ---: | ---: | ---: | ---: |
| 12x24 | 2.52e-13 | 1.32e-13 | 1.71e-13 | 8.10e-10 |
| 24x48 | 1.80e-13 | 9.89e-14 | 1.09e-13 | 3.65e-10 |

These values are refinement differences, not estimates of total
physical modeling error. The total-strain convention is explicit,
including polarization factor. T is not treated as a zero-response
channel. Joint broadband and covariance pilot runtime 6.78 s, peak
RSS 40,028 KiB. No HEALPix map, anisotropic foreground, stochastic
injection, higher-order velocity response or global nonstationary
covariance is certified here.

## Rust CPU-parallel angular covariance qualification

The [manual ESA workflow, run 52419218952](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52419218952), on commit `fe629dd3fb1e6e86448e22afba732ebcb7eeaadb`, passed all laser, secondary-noise, directional, broadband, angular and external reference steps on 2026-12-29. The native angular comparison uses the same four CReMA epochs, 16 frequency bins and 24x48 nodes as the Python reference. Python still prepares the retarded geometry; Rust evaluates the independent frequency-parallel angular sum and PyO3 exposes the result. The pilot asserts exact equality of the AET output with one and four workers, and a maximum relative matrix Frobenius difference below 2e-10 against Python.

| Metric | Observed |
| --- | ---: |
| Maximum relative AET matrix Frobenius error (Rust vs Python) | 1.06734e-12 |
| Native angular call, 1 worker | 0.16987 s |
| Native angular call, 4 workers | 0.11821 s |
| Whole directional pilot runtime (all Python and native calls) | 4.03664 s |
| Whole pilot peak RSS | 69,596 KiB |

The native call durations include Python geometry preparation, binding and AET basis conversion. The whole-pilot RSS is not Rust-only. These are single-run bounded observations, not a statistically controlled speedup or memory-scaling benchmark. Retarded geometry, sampled broadband, GPU and distributed kernels remain unqualified as native implementations. Reproduce with the manual workflow or install the pinned native package and run `OPENBLAS_NUM_THREADS=1 python scripts/directional_response_pilot.py /path/to/esa-orbits --native`.

## Independent Rust geometric orbit and broadband response

[Manual CReMA 2.0 workflow 52473195452](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52473195452), commit `f3110f4cce366ac7b86629727749513f18cc655d`, passed all steps, including the independent DDPC/PyTDI comparison of the reference response. Rust owns the degree-seven confluent Hermite ephemeris interpolant, implicit retarded light-cone solve, delay derivative, sampled cubic strain and noncommutative TDI delay chains. Python loads the checked OEM source and supplies strain samples; it no longer evaluates native broadband paths. Native geometry and waveform holders expose explicit support validity and retain the reference implementation.

| Metric | Measurement |
| --- | ---: |
| Six-link maximum geometric position difference | 1.526e-5 m |
| Maximum velocity difference | 7.276e-12 m/s |
| Maximum retarded delay difference | 4.974e-14 s |
| Maximum delay-rate difference | 3.698e-20 |
| Maximum relative broadband XYZ RMS vs Python across all three strain cadences | 3.764e-14 |
| Native broadband call, one worker (range over three cadences) | 0.01402-0.01433 s |
| Native broadband call, four workers | 0.00445-0.00546 s |
| Full directional pilot peak RSS (all implementations) | 73,240 KiB |

Four orbital epochs and six links are checked against the reference
geometry. The 32-mode TDI-2 broadband fixture checks native/Python
parity at 1, 0.5 and 0.25 s strain cadence, separately from interpolation
error against analytic harmonic response. One/four-worker output is
bitwise identical. This is a geometric heliocentric comparison, not
an independent relativistic SSB orbit validation, fully native angular
geometry, stochastic injection, dense scaling or GPU qualification.
These timings are bounded single-run measurements, not general HPC
speedup claims.

## Directional maps and HEALPix skies (TDI-03.1 / TDI-03.4)

`lisa_tdi.sky_map` gives the complex response amplitude per direction and
polarization, on any time and frequency grid, and its contraction with a
`HealpixMap`. A map states its ordering (RING or NESTED) and frame
(equatorial, galactic or ecliptic); neither has a default.

Conventions:

- A pixel direction n points to the source and waves propagate along k = -n.
- Equatorial axes are those of the ephemeris (EME2000), taken as J2000.
- The polarization axes are u, east in the frame of the map, and v = k x u,
  south. e_plus = uu-vv and e_cross = uv+vu. Q therefore has the opposite sign
  of maps using south-south minus east-east.
- `intensity` is the one-sided strain PSD per steradian summed over both
  polarizations. The map 1/(4 pi) gives the isotropic response. Q, U and V maps
  are optional. The output unit is (fractional frequency)^2/Hz for a map in
  1/Hz/sr.
- Maps are sampled at pixel centres, without pixel window.

| Local qualification | Result |
|---|---:|
| Pixel centres against healpy, eight nside from 1 to 256, both orderings | 1e-15 |
| Galactic and ecliptic axes against healpy | 3.6e-8 and 2.5e-7 |
| Low-frequency response to ten harmonics, l = 0 to 5, nside 16, against the closed-form antenna pattern | 2e-3 of the monopole (tolerance) |
| Response at 30 mHz to six harmonics, nside 16, against Gauss-Legendre sums of the single-wave response | 1e-3 (tolerance) |
| Same map in RING and NESTED order | 1e-12 (tolerance) |
| Map and detector turned together, three frames | 1e-9 (tolerance) |

The healpy comparison was a one-time local run; eight pixel centres of each
ordering are kept in the tests.

`scripts/sky_map_pilot.py` computes the TDI-2 AET response to all harmonics up to
l = 6 on four CReMA epochs, from 0.1 to 100 mHz. HEALPix sums are compared with a
40 x 80 Gauss-Legendre reference, itself stable to 3e-13:

| nside | Pixels | Largest multipole error, relative to the strongest channel | Isotropic A, E and T autos |
|---:|---:|---:|---:|
| 4 | 192 | 3.2% | 0.53% |
| 8 | 768 | 0.78% | 0.13% |
| 16 | 3072 | 0.19% | 0.031% |
| 32 | 12288 | 0.048% | 0.0078% |

The error falls by four at each step, so nside 16 is enough for 0.2%. At low
frequency A and E respond only to l = 0, 2 and 4. Odd degrees appear with
frequency, mostly in the spectra between T and A or E: at 20 mHz the dipole term
of AT is 0.58 of the square root of the isotropic AA and TT powers.

`lisa_tdi.native_sky.sky_map_response_native` is the Rust form, for several maps
at once. It agrees with the Python reference within 1.4e-13 on the 49 harmonics
at nside 16 and gives the same bits with one and four workers. On the pilot host
these 49 maps take 0.13 s with one worker and 0.06 s with four; the reference,
which handles one map per call, takes 5.9 s. This is a single run.

Limits: leading-order response without velocity-dependent terms, time-local, and
no pixel window. Harmonics are synthetic; no source population is used. The
dense comparison with an independent simulator is in the next section.
[Measurements](results/sky-map-crema.json).

## Dense comparison with an external simulator (TDI-03.3a)

`scripts/external_map_pilot.py` compares the complex AET covariance of every
direction with lisagwresponse 4.0.0 links combined by PyTDI 2.1.0. It covers 192
HEALPix directions, 31 frequencies and six epochs over ten months, for TDI-1 and
TDI-2: 71,424 comparisons. Sixteen frequencies span 0.1 to 100 mHz. Fifteen lie
on 1, 2 and 3 times 1/(4 light times), or within 0.01% and 1% of them, where TDI-1
or TDI-2 vanishes. Both sides use the same spacecraft positions and light times.

PyTDI is linear in the link samples, so its output at one sample is read once per
epoch as a matrix, and checked against a direct call.

| Largest difference | Smooth grid | Transfer zeros |
|---|---:|---:|
| Any AET covariance element of one direction, over the strongest channel in that direction | 6.0e-10 | 2.8e-8 |
| Any element, over the sky-averaged powers of its two channels | 2.8e-7 | 2.3e-8 |
| Response to harmonics up to l = 6, over the strongest channel | 1.2e-10 | 1.2e-9 |
| Absolute, (fractional frequency/strain)^2 | 3.1e-12 | 9.1e-13 |

The two largest values have simple causes. The 2.8e-8 is at a TDI-2 null, where
almost no signal remains. The 2.8e-7 is in TT below 1 mHz, where T is 3e4 to 3e5
times weaker in power than A at 0.1 mHz; above 1 mHz, TT stays within 1.1e-8.

Waves nearly parallel to a link, both ways, six links, three frequencies, six
epochs. Differences are relative to the response of all links together:

| Angle to the link (rad) | Largest difference | Cases undefined in the reference |
|---:|---:|---:|
| 0 | 1.5e-31 | 69 of 216 |
| 1e-6 to 1e-2 | 1.4e-13 | 0 |
| 0.1 | 1.6e-11 | 0 |

For a wave exactly along a link the reference divides by zero in some cases. The
local form has no such division and stays finite.

Limits: shared orbits and light times, so orbit and time conventions are not
tested here (TDI-03.2e). Both sides use the leading-order response, without
velocity-dependent terms (TDI-03.2d). The workflow runs two of the six epochs.
[Measurements](results/external-map-crema.json).

## Velocity-dependent response corrections (TDI-03.2d)

`velocity_response.py` and the Rust kernel `velocity.rs` give the part of the GW
response that is first order in spacecraft velocity, from Eq. (39) of van der
Steen et al., [arXiv:2509.10038v3](https://arxiv.org/abs/2509.10038v3). It is
returned separately, to be added to the sampled-strain response. The published
terms are regrouped into four parts that stay finite for a wave along a link:

| Part | Published terms |
|---|---|
| `boost` + `differential` | localized redshift and both point-ahead terms |
| `line_of_sight` | line of sight bent by the wave, times the relative velocity |
| `spacecraft` | velocity change of the free-falling spacecraft |

These terms change the frequency shift of a link. The delay-rate Jacobians of the
TDI chain are a separate factor, applied equally to both responses.

### Independent check

The tests do not reuse the published terms. They solve the photon travel time
between free-falling masses in the wave, by a complex step in strain, and
differentiate it in time.

| Velocity over c | Largest link response | Largest correction | Left after correction |
|---:|---:|---:|---:|
| 1e-3 | 0.238 | 7.2e-4 | 1.4e-6 |
| 1e-4 | 0.237 | 7.2e-5 | 1.4e-8 |

The remainder falls by 100 when the velocity falls by 10: it is second order.
TDI-1 and TDI-2 pass the same check against the derivative of the total phase.

### Loud black-hole binary

`scripts/velocity_response_pilot.py` uses the (2,2) mode of IMRPhenomT (LALSuite
8.0.2): redshifted mass 5e6 solar masses, equal masses, spins 0.7, 6.8 Gpc, last
10.4 days, TDI-2 A and E, 48 sky directions, mergers on days 30 and 121.

| Over the 96 cases | Median (day 30, day 121) | Largest |
|---|---:|---:|
| SNR of the residual when the terms are left out | 1.27, 1.31 | 2.01 |
| Same, over the signal SNR | 7.5e-5, 8.6e-5 | 1.9e-4 |
| Same, after fitting one amplitude, phase and time shift | 0.47, 0.56 | 1.88 |

The signal SNR runs from 1.0e4 to 2.8e4. The largest values agree with the paper,
which quotes about 2 and 0.02%. In the case with the largest residual:

- the spacecraft part alone gives 2.05, line of sight 0.31, boost 0.09 and
  differential 0.03;
- the mean phase shift is 1.0e-4 rad, and stays so at 1e6 and 2e7 solar masses,
  where the residual SNR is 0.57 and 1.39;
- near merger the terms are 1.8e-4 of the signal, against 7.0e-8 for ignoring the
  delay-rate Jacobians.

Rust and Python corrections agree within 3.4e-13. The run took 4 min 30 s with ten
workers; the workflow runs 12 directions and one merger day.

Limits: first order in velocity and strain; spacecraft velocities are relative to
the Sun, not the solar-system barycentre; SciRD noise with equal arms and no
Galactic foreground; one mode and the last days only; no parameter estimation, so
the effect on source parameters is not known. The harmonic, sky-map and
stochastic responses remain leading order.
[Measurements](results/velocity-response-crema.json).
