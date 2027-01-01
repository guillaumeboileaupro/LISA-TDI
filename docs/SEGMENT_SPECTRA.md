# A/E/T spectra along the orbit (TDI-05.2)

What a spectral estimate of one record says about the theoretical A/E/T
cross-spectral matrix (CSD), at 13 epochs 28 days apart (days 0 to 336 after
2038-01-01 TCB).

Setup: ESA CReMA 2.0 orbit, TDI-2, isotropic f^-3 strain without instrument
noise. Records last 8192 s at 0.5 Hz, analysed from 4 to 70 mHz. The strain is
generated from 3 to 72 mHz.

`src/lisa_tdi/segment_spectra.py` keeps four results apart:

| Result | GW-Core kind | Meaning |
|---|---|---|
| Theory | `theoretical_covariance` | Response at mid-record times strain density |
| Periodogram | `single_periodogram` | Whole record, rectangular window |
| Welch | `averaged_empirical_csd` | Same record, 15 Hann segments of 1024 s, half overlapping |
| Expected estimate | plain array | Theory seen through the window, without scatter |

TDI-2 responses nearly vanish at multiples of 30.07 mHz. "Near zeros" means within
1 mHz of one. Errors are scaled by the auto-spectra at the same frequency.

## Estimates against theory

| | Periodogram | Welch |
|---|---:|---:|
| Scatter of one auto-spectrum bin, measured A / E / T | 1.02 / 1.11 / 1.01 | 0.266 / 0.271 / 0.268 |
| Scatter predicted by GW-Core | 1.00 | 0.265 |
| Median window error away from zeros, A / E / T | 0.5 / 0.5 / 0.6 % | 0.9 / 0.9 / 1.4 % |
| Bins with a window error above 10 %, A / E / T | 26 / 26 / 23 % | 22 / 22 / 17 % |
| Largest window error at least 4 mHz from a zero, A / E / T | 1.5 / 1.4 / 182 | 0.16 / 0.16 / 0.33 |

- **Normalization and phases hold.** Over 52 random records with moving arms, each
  estimate divided by its expected matrix, cross-spectra included, averages to the
  identity within 1.8 standard errors (periodogram) and 1.0 (Welch).
- **Both estimates are biased near the zeros.** Power leaking from neighbouring
  frequencies fills them: up to 6e8 times the theory for the periodogram and 66
  times for Welch. Averaging more records does not remove this.
- **T at low frequency is biased too.** It is so weak at 4 mHz that the rectangular
  window overestimates it 182 times.
- Compare an estimate with `expected_estimate()`, not with the theory at the same
  frequency, in these regions.

## CSD over the year

Largest coherence over the 13 epochs:

| Frequency (mHz) | 4 | 10 | 20 | 40 | 50 | 68 |
|---|---:|---:|---:|---:|---:|---:|
| A-E | 0.002 | 0.003 | 0.009 | 0.007 | 0.037 | 0.060 |
| A-T | 0.995 | 0.749 | 0.237 | 0.038 | 0.016 | 0.086 |
| E-T | 0.974 | 0.775 | 0.216 | 0.035 | 0.015 | 0.076 |

- With unequal arms the signal in T at low frequency is mostly a copy of A and E.
  Treating the three channels as independent is wrong there for the signal.
- Away from the zeros, auto-spectra move from their yearly mean by up to 93 %, 105 %
  and 155 % in A, E and T.
- Within one record the change is small: the mean over Welch segments differs from
  the mid-record response by at most 4.5e-5, or 1.7e-4 near zeros.

## Numerical precision

Largest error over the 13 epochs, 1 to 70 mHz, against 24 x 48 sky nodes:

| Sky nodes | Away from zeros | Near zeros |
|---|---:|---:|
| 4 x 8 | 5.8e-2 | 4.8e-2 |
| 6 x 12 | 5.7e-5 | 4.1e-5 |
| 8 x 16 | 1.9e-8 | 1.3e-8 |

Cubic interpolation of a tabulated response, 4 to 70 mHz:

| Step | Away from zeros | Near zeros |
|---|---:|---:|
| 0.25 mHz | 1.2e-3 | 30 |
| 0.5 mHz | 3.8e-2 | 320 |
| 1 mHz | 0.46 | 3000 |
| 3.5 days | 6.9e-4 | 0.09 |
| 7 days | 7.3e-3 | 1.7 |
| 14 days | 7.0e-2 | 31 |

Frequency steps are tested at day 100, epoch steps on 60 random dates. Do not
interpolate near the zeros: compute the response directly, which is cheap (below).

## Time and memory

Single local run of 3 min 36 s, `--workers 4`, 12 logical CPUs:

| Step | Time (s) | Peak process memory (MiB) |
|---|---:|---:|
| Response, 13 epochs x 512 frequencies x 72 nodes, Python | 2.7 | not separable |
| Same, native, 1 worker | 1.4 | not separable |
| Same, native, 4 workers | 0.8 | not separable |
| All theory along the orbit | 18 | 121 |
| Expected estimates | 9.5 | 94 |
| 52 random records with both estimates | 172 | 159 |

The path cache takes 15.8 MB per record. Native and Python responses agree within
5.5e-16 of the strongest entry. That is 1.4e-9 of T at 4 mHz, where T is about
1e-7 of A.

## Limits

- Signal only. Instrument noise changes how much leakage matters in each channel.
- One strain spectrum with sharp band edges, one record length and one segment
  length. The biases depend on all of these.
- Expected estimates ignore the Doppler shift, at most 0.06 of a periodogram bin
  and 0.007 of a Welch bin.
- Periodogram and Welch use the same samples and are not independent.
- `segment_spectra.py` is a Python diagnostic; only the response and the records
  use native code.

## Reproduce

```bash
python -m pip install -r requirements-pilot.txt -r requirements-covariance.txt -e ".[spectral]" ./native/python
OPENBLAS_NUM_THREADS=1 python scripts/segment_spectra_pilot.py ESA_DIRECTORY
```

CI runs one random record per epoch (`--realizations 1`).
[Measurements](results/segment-spectra-crema.json), with the GW-Core metadata of
the first theory, periodogram and Welch records.
