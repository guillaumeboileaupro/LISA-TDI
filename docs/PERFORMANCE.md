# Performance and distribution (TDI-06)

## Sampled eta and Michelson in blocks (TDI-06.1)

`lisa_tdi.native_retarded` processes a record in blocks of 65,536 samples. Each block
reads only the samples its delays need, so memory beyond input and output is bounded.
`rows=(first,stop)` computes one part of the result, and the input can be a
`numpy.memmap`: a long record can be shared between independent tasks.

The result is the same bit for bit whatever the block size, the number of workers and
the split into rows. Validity always refers to the whole record.

```python
links = np.memmap("links.f64", dtype=float, mode="r", shape=(samples, 6))
part = michelson_xyz_native(links, start_s=0., cadence_s=.25, delays=table, generation=2,
                            observable=Measurement.FRACTIONAL_FREQUENCY,
                            workers=4, rows=(first, stop))
```

Each task of a batch system calls this with its own rows and writes its own part.

### Measurements

`scripts/sampled_scaling_pilot.py`, Intel i7-10850H (6 cores, 12 threads), 4 Hz,
TDI-2, degree 15, 1,048,576 samples (3 days):

| Workers | Eta links | TDI-2 |
|---:|---:|---:|
| 1 | 1.53 s | 4.25 s |
| 2 | 0.88 s | 2.35 s |
| 4 | 0.62 s | 1.20 s |
| 12 | 0.62 s | 0.70 s |

Four independent one-worker tasks on the same file: 1.3 s with process start, and a
file identical to the single run.

Peak memory added by TDI-2 is 40 bytes per sample, 35 of which are the result (values,
validity and times). The previous version passed Python lists and needed about 650
bytes per sample, for 262,144 samples. With 12 workers the same size took 0.69 s and
now takes 0.23 s.

Agreement with the Python reference: 5e-14 for TDI and 1e-13 for eta, on inputs of
order one. [Measurements](results/sampled-scaling.json).

### Limits

- Eta stops gaining after 4 workers: preparing blocks in Python is serial.
- One machine, single runs, white noise on synthetic arms. Independent tasks were
  tested as local processes, not on a cluster.
- No GPU measurement: this machine has none supported by CUDA or ROCm.
