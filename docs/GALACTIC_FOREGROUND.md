# Galactic foreground and orbital modulation

`lisa_tdi.anisotropic_sky` draws an unpolarized Gaussian sky whose directions
carry fractions of the total strain power. `power_weighted_sky` takes source
directions in the ephemeris axes (EME2000 for CReMA), and
`GALACTIC_TO_EQUATORIAL` rotates Galactic coordinates into them. The existing
frozen and moving projectors apply unchanged. Random streams are separate from
the isotropic sky and the noise.

The intensity map and spectrum are inputs. The pilot uses an illustrative disc
and bulge density, and a controlled f^-7/3 spectrum cut off near 2 mHz.

## Measurements - 2026-12-30, local

Four epochs (days 0, 91, 182, 273), TDI-2, two 5120 s Hann segments per record,
bins 3..25 (0.6 to 4.9 mHz), 64 independent realizations per epoch.
[Full results](results/galactic-foreground-crema.json).

**Segment CSD against the time-local model.** Differences are scaled by the
auto spectra. The sampling error expected from 128 segments is 0.088.

| Component | RMS difference | Largest difference | Largest leakage effect |
| --- | ---: | ---: | ---: |
| SGWB | 0.088 | 0.24 | 0.09 |
| Noise | 0.092 | 0.30 | 0.18 |
| Galactic foreground | 0.089 | 0.26 | 0.14 |
| Mixed | 0.090 | 0.27 | 0.17 |

The leakage column compares the model with and without the Hann window. The
measured CSDs are compared with the windowed model.

**Power along the orbit.** Whitened A and E band power, relative to the mean
of the four epochs, predicted / measured:

| Component | Day 0 | Day 91 | Day 182 | Day 273 | Chi2 for constant power (3 dof) |
| --- | ---: | ---: | ---: | ---: | ---: |
| SGWB | 0.99 / 1.01 | 1.00 / 0.96 | 1.00 / 0.98 | 1.01 / 0.98 | 3.4 |
| Noise | 0.99 / 0.96 | 1.00 / 1.03 | 1.00 / 0.99 | 1.01 / 1.04 | 19 |
| Galactic foreground | 1.23 / 1.21 | 0.85 / 0.84 | 1.41 / 1.37 | 0.51 / 0.50 | 1880 |
| Mixed | 1.07 / 1.06 | 0.96 / 0.94 | 1.13 / 1.14 | 0.85 / 0.84 | 186 |

The foreground is not stationary over the orbit; at 1 mHz its predicted power
in A varies between 0.50 and 1.35 of the yearly mean.

The noise and SGWB values scatter more than expected (chi2 of 14 and 12 for 4
degrees of freedom against the predictions). For the noise, the exact
expectation of the moving path, without random draws, agrees with the model to
6.9e-5 scaled, so this is sampling scatter. For the SGWB, 200 other draws per
epoch stayed within 1.8 sigma; that rerun is not part of the pilot.

## Limits

- The map uses 96 directions; 768 directions change the scaled response by at
  most 1.2%.
- Gaussian foreground only: no population synthesis, resolved binaries,
  subtraction or non-Gaussianity. Amplitude and cutoff are not fitted.
- Within a record the time-local model freezes the geometry at its centre.
- Reduced OMS/TM noise at illustrative levels; 0.3 to 6 mHz latent band.

## Run

```bash
OPENBLAS_NUM_THREADS=1 python scripts/galactic_foreground_pilot.py /path/to/esa/oem --realizations 64
```

About 3.5 minutes; the CI uses 16 realizations.
