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

Measured evidence is recorded only after CI passes. The scope excludes
full relativistic geometry, velocity-dependent physical GW corrections,
quadrature/long-duration convergence, measured instrument calibration,
noise/foreground mixtures and inference.
