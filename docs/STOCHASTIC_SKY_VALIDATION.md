# Independent broadband SGWB sky realizations

## Physical and numerical contract

For the total one-sided strain PSD S_h(f) summed over sky and both
polarizations, a quadrature cell d with solid-angle weight w_d has
independent per-polarization PSD S_h(f) w_d/(8*pi). The sky weights sum
to 4*pi. For a real latent periodic record on N samples at fs, every
interior unnormalized complex rFFT coefficient has independent real
and imaginary standard deviations sqrt(fs*N*S_h*w_d/(32*pi)).
DC and even-N Nyquist are zero. The latent source is defined at the
heliocentric origin of the declared ephemeris, not at a moving detector;
each projected mode retains the origin-dependent phase.

The pinned GW-Core IndependentSpectrumSampler owns the diagonal FFT
contract. The seed hierarchy is PCG64/SeedSequence with root seed,
realization identity and sky-node index; the two polarizations are
independent draws in that stream. The manifest contains the sample
grid, positive band, PSD and ordered sky SHA-256, seed and NumPy version.
No random vector is drawn directly from a projected detector covariance.

The Rust FrozenSkyTransfer constructs retarded path terms at one epoch
and evaluates complex leading-order TDI-1/2 harmonic transfer coefficients
without the epoch carrier. Draw Fourier output by summing independent
weighted sky-mode coefficients. In moving observations the native geometry
is prepared once on the observation samples and the actual time-dependent
retarded paths are used. Strain and analytic derivatives are synthesized
by irFFT on the finite latent grid and sampled via native Hermite secants.
The conservative support bound includes all directions and both ends of all
links; invalid support is rejected, not filled or periodically wrapped
during projection.

## Numerical acceptance

- Independent harmonic oracle (absolute phase, unequal directed delays),
  native worker determinism, strict input/cache budgets, zero DC and
  retarded support rejection.
- Stationary synthetic geometry: compare exact frozen Fourier projection
  with native sampled time-domain response on the same latent realization;
  separately identify cubic interpolation error.
- 256 independent latent realizations for full-grid AET CSD. Normalize
  complex residuals by sqrt(C_ii C_jj), not a potentially zero cross term.
- 48 paired full moving vs frozen realizations on a 256-sample, 0.5 Hz
  CReMA segment. Use a 4 Hz, 8192-sample source grid with explicit support
  and a controlled f^-3 strain model over 4-70 mHz. The 4x8 sky quadrature
  is a bounded fixture, not a convergence-certified physical sky map.
- Independently validate the exact frozen finite-window periodogram
  expectation. With only interior latent modes, df=fs_lat/N_lat and the
  boxcar DFT window W, its unnormalized Fourier covariance is
  df/2 sum_l (|W(f_l-f_k)|^2 C_l + |W(-f_l-f_k)|^2 C_l*).
  Apply one-sided FFT density factors for observation fs, length and
  endpoints. A direct DFT basis-factor oracle checks both frequency signs,
  complex cross phase and exact normalization.
- Compare ensemble CSDs and paired differences, verify discrete Parseval
  per realization. Finite-window bins are correlated; do not treat them
  as independent proper-complex likelihood observations.

Run the pinned ESA workflow or:

```bash
python -m pip install -r requirements-pilot.txt -e ".[spectral]" ./native/python
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/stochastic_sky_pilot.py /path/to/esa/oem
```

The bounded qualification below passed CI. The scope excludes
full relativistic geometry, velocity-dependent physical GW corrections,
quadrature/long-duration convergence, measured instrument calibration,
noise/foreground mixtures and inference.

## Measured evidence - 2026-12-29

[Repository checks 52485596910](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52485596910)
and [ESA run 52485596963](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52485596963)
passed on commit `42b4333a225acb1841fcc222ce7ded04729a258a`.
The ESA pilot used CReMA 2.0 MIDA -20 deg heliocentric Euclidean
geometry, epoch 2038-01-01T00:00:00 TCB, TDI-2; root seed 20261229,
NumPy 2.3.5, 32 sky nodes, 135 active latent bins. The latent record
starts at -900 s; actual positive grid band is 0.00439453125 to
0.06982421875 Hz. Conservative retarded support is [-575.84205699,
1011.09203455] s.

| Comparison | Realizations | Max auto-scaled error | RMS auto-scaled error | Integrated trace ratio |
| --- | ---: | ---: | ---: | ---: |
| Frozen grid vs quadrature | 256 | 0.228382 | 0.0631422 | 1.00760038 |
| Frozen short-window vs exact expectation | 48 | 0.379456 | 0.148944 | 1.00184987 |
| Moving short-window vs frozen expectation | 48 | 0.379190 | 0.148950 | 1.00189906 |
| Paired moving vs frozen short-window | 48 | 0.00282710 | 0.000907781 | 1.00004910 |

The paired maximum relative time-series RMS errors for A/E/T were
0.00284515, 0.00268947 and 0.01060507, respectively. Frozen ensemble
IDs 0-255 and moving IDs 0-47 share their matching latent draws, not
independent frozen/moving sets. The empirical ensemble errors are not
deterministic response-kernel tolerances.

The native geometry and frozen transfer caches used 985,088 and
414,720 bytes, respectively; the whole pilot ran in 6.571 s with peak
RSS 68,208 KiB. These are single-run process-level measurements,
not scaling or GPU qualification. See the ESA job log for the full
input and PSD/sky digest manifest. No globally stationary moving-arm
PSD, long-duration/sky convergence or astrophysical foreground
separation is established by this pilot.

## Convergence along the orbit - 2026-12-30, local

`scripts/sgwb_convergence_pilot.py`, 53 s, 4 workers.
[Full results](results/sgwb-convergence-crema.json). Errors are scaled by the
auto spectra, over A, E and T. Epochs: days 0, 91, 182 and 273.

**Sky quadrature**, against 24 x 48 nodes, worst epoch:

| Nodes | 4 mHz | 20 mHz | 40 mHz | 70 mHz |
| --- | ---: | ---: | ---: | ---: |
| 4 x 8 | 5.7e-7 | 6.0e-4 | 2.3e-3 | 2.1e-2 |
| 6 x 12 | 9.2e-11 | 4.8e-9 | 2.8e-7 | 3.2e-5 |
| 8 x 16 | 1.9e-10 | 4.2e-13 | 1.9e-11 | 2.1e-8 |

The 4 x 8 sky of the earlier pilot is too coarse near 70 mHz; use 6 x 12.

**Latent cadence**, strain sampled then interpolated, against exact harmonics
up to 70 mHz: relative RMS error in A of 5.6e-5, 4.1e-6, 2.8e-7 and 1.1e-8 at
0.5, 1, 2 and 4 Hz. T is up to 13 times worse.

**Latent duration**, largest error of the expected 512 s CSD, against 131072 s:

| Latent record | Sharp band edges | Smooth band edges |
| --- | ---: | ---: |
| 2048 s | 4.1e-3 | 2.2e-5 |
| 4096 s | 1.9e-3 | 4.3e-6 |
| 8192 s | 2.8e-4 | 5.1e-7 |
| 16384 s | 1.1e-3 | 4.4e-8 |

Convergence is regular only with smooth band edges.

**Motion**, exact moving expectation against the response frozen at
mid-record: at most 4.2e-4 in band for 512 s (4 to 70 mHz) and 2.2e-4 for
5120 s (0.3 to 6 mHz), over the four epochs. The share of power outside the
band comes from the rectangular window: 1.4% and 7% in A, with or without
motion. The Doppler shift stays below 0.4% of a frequency bin.

**Long record**, 16 separate segments of 512 s, 8 realizations: the averaging
error decreases as one over the square root of the number of segments (ratio
0.99 to 1.03). Neighbouring segments are not independent with a rectangular
window: their coherence is 0.29 / 0.25 / 0.22 in A / E / T, against 0.09
expected from sampling alone. With a Hann window it is 0.08 / 0.09 / 0.08.

**Memory**: the geometry cache takes 3848 bytes per sample, so 15.8 MB for
8192 s at 0.5 Hz. Peak process memory is 253 MiB.

Not covered: records longer than 8192 s, other spectra, and correlations
between segments below the sampling level of 120 pairs.
