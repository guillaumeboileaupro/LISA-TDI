# Independent signal and noise observations

`lisa_tdi.mixture` composes SGWB-only, noise-only and mixed observations.

- `SecondaryNoiseDraws`: independent OMS/TM drivers on a finite periodic
  grid, with a seed stream separate from the sky one even for equal root seeds.
- `MovingSecondaryProjector`: the drivers through moving, differentiated TDI
  paths, evaluated at the retarded epochs without interpolation. Paths outside
  one latent period are rejected.
- `ObservationComponent`, `ObservationMixture`: exact sample sum. Components
  must share one contract (time grid, channels, calibration, observable) and
  must not share a random stream. The manifest keeps every component's draws.
- `cross_power_std`, `gaussian_divergence`: size of the signal-noise cross
  term, and expected log-likelihood lost by an approximate covariance.

## Measurements - 2026-12-30, local

First CReMA epoch, TDI-2, 512 s at 0.5 Hz, two separate 256 s Hann segments,
bins 3..15 (12 to 59 mHz), 156 coordinates, 256 realizations.
[Full results](results/signal-noise-mixture-crema.json).

| Check | Result |
| --- | ---: |
| Noise operator against the native spectral kernel, scaled covariance | 4.7e-14 |
| Sky time path against its harmonic operator, relative RMS, A/E/T | 1.7e-8 / 1.7e-8 / 1.3e-7 |
| Mean chi2 per coordinate: SGWB / noise / mixed | 1.01 / 1.01 / 1.01 (2.1 / 0.9 / 1.1 sigma) |
| Cross-term scatter over prediction, A/E/T | 1.03 / 1.00 / 1.08 |

**Cross terms.** They average to zero over realizations, but not in one
record. Here the signal power is 1.2% of the noise power in A and E, and over
the full record the cross term scatters by 3.1 times the signal power. The
noise power itself scatters by 29 times the signal power.

**Covariance approximations.** Expected log-likelihood loss, in nats for this
512 s record:

| Approximation | SGWB | Noise | Mixed |
| --- | ---: | ---: | ---: |
| Frozen at the record centre | 8.6e-6 | 2.3e-10 | 2.4e-10 |
| Frozen, 1 day old | 3.2e-3 | 9.9e-5 | 9.8e-5 |
| Frozen, 7 days old | 0.16 | 4.8e-3 | 4.8e-3 |
| Frozen, 30 days old | 2.7 | 0.080 | 0.079 |
| Independent segments | 4.3 | 4.1 | 4.0 |
| Independent segments and bins | 111 | 121 | 121 |

Freezing the arms is harmless on this record. Neglecting the correlation
between adjacent segments or bins is not.

## Limits

- One epoch and one short record; losses on longer records are not measured.
- The latent band is cut sharply at 4 and 70 mHz. Its share in the correlation
  between segments is not measured.
- Illustrative noise levels, controlled f^-3 strain, 4 x 8 sky nodes. The
  signal-to-noise ratio is that of this fixture, not a sensitivity.
- Reduced OMS/TM noise only; no laser, clock or bench noise, no foreground.
- Half-overlapping Hann segments with all these bins give a singular
  covariance: more coordinates than modes in the band.

## Run

```bash
OPENBLAS_NUM_THREADS=1 python scripts/signal_noise_mixture_pilot.py /path/to/esa/oem
```

The default is 64 realizations; the table uses `--realizations 256` (85 s).
