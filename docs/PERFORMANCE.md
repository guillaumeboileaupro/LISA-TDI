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

## Sky and spectral kernels on dense grids (TDI-06.3)

The sky kernels process 64 directions at a time, and the spectral kernel four paths at a
time, with a vectorized sine and cosine. AVX2 is used when the processor has it; without
it the result is the same bit for bit. The output does not depend on the number of
workers. `isotropic_xyz_response_native` and `sky_map_response_native` also accept a
`NativeGeometry`: paths then take about 1 ms per epoch instead of 30 ms.

### Measurements

`scripts/dense_grid_pilot.py`, same machine, ESA CReMA orbits, day 30, TDI-2.

Sky response, one epoch and 1000 frequencies:

| Case | Directions | 1 worker | 4 workers | 12 workers |
|---|---:|---:|---:|---:|
| Isotropic, 24 x 48 | 1152 | 1.00 s | 0.24 s | 0.14 s |
| One map, nside 16 | 3072 | 2.94 s | 0.74 s | 0.44 s |
| Eight maps, nside 16 | 3072 | 3.37 s | 0.81 s | 0.47 s |

Before the change, the isotropic case took 2.86, 0.69 and 0.46 s. Peak memory added is
below 10 MiB in every case.

Spectral band covariance, segments of 256 samples, bandwidth 2:

| Noises | Segments | Frequency nodes | 1 worker | 4 workers | 12 workers | Peak memory added |
|---:|---:|---:|---:|---:|---:|---:|
| 12 | 24 | 256 | 2.43 s | 0.76 s | 0.75 s | 29 MiB |
| 39 | 24 | 256 | 6.79 s | 2.27 s | 2.47 s | 69 MiB |
| 39 | 24 | 512 | 13.1 s | 4.5 s | 4.7 s | 69 MiB |
| 39 | 48 | 256 | 13.3 s | 4.9 s | 4.8 s | 141 MiB |

Time is proportional to segments and to nodes. Before the change, the first two cases
took 3.2 to 3.5 s and 8.2 to 8.3 s with one worker. Memory is the largest of the three
worker counts.

### Precision of each channel

Relative error of the isotropic response against an 80-bit sum over the same paths and
72 directions:

| Frequency | T/A | A | E | T |
|---|---:|---:|---:|---:|
| 0.01 mHz | 1.4e-5 | 9e-11 | 8e-12 | 2e-8 |
| 0.1 mHz | 1.4e-5 | 8e-13 | 4e-15 | 1.1e-10 |
| 1 mHz | 1.4e-5 | 9e-15 | 1e-16 | 3e-12 |
| First four TDI zeros | 0.16 to 2.1 | 2.4e-12 | 4e-13 | 7e-12 |

The last line gives the largest error over the four zeros. T loses precision at low
frequency because it is a small difference of large terms, but double precision is
enough: no change of algorithm is needed. Precision of the spectral kernel near zeros is
checked by `near_null_pilot.py`. [Measurements](results/dense-grid-crema.json).

### Is a GPU needed?

Not for the sky response: a one-year grid of 365 epochs and 1000 frequencies at nside 16
would take about 3 minutes with 12 workers, by extrapolation. The spectral covariance is
the slower kernel, and stops gaining after 4 workers in these cases. Sharing its
segments between more workers or tasks comes before a GPU version.

### Limits

- One machine, single runs: times vary by about 15 %.
- The 80-bit sum checks arithmetic only, not paths or angular resolution.
- One epoch. The full 57-noise model and the day-long band were not timed here.

## Sampled strain response in blocks (TDI-06.6)

`link_strain_response_native`, `xyz_strain_response_native` and the two velocity
corrections process at most 65,536 times together. Each block reads only the strain
samples it needs, so the strain can be a `numpy.memmap` larger than memory. Give a part
of the times to share the work between tasks: the values are the same bit for bit.

`NativeStrain` no longer copies its arrays. Do not change them while it is in use.

`scripts/sampled_strain_pilot.py`, ESA CReMA orbits, day 30, 4 Hz, TDI-2:

| Samples | Backend | 1 worker | 4 workers | 12 workers | Memory added per sample |
|---:|---|---:|---:|---:|---:|
| 16,384 | Python | 2.2 s | | | 540 bytes |
| 16,384 | Rust | 0.48 s | | | 256 bytes |
| 262,144 | Rust | 7.3 s | 1.9 s | 1.3 s | 91 bytes |
| 1,048,576 | Rust | 29.4 s | 8.1 s | 5.0 s | 50 bytes |

The fixed size of a block explains the larger figures of short records. Of the 50 bytes,
43 are the result, its validity and the strain pages read from disk. Before, 262,144
samples took about 500 bytes per sample, and 1.5 s with 12 workers.

Results are bit-identical to the previous version for the leading-order response, and
within 5e-19 for the velocity corrections (values near 5e-4). Rust and Python
agree within 6e-7 of each channel's RMS at 0.1 mHz, 1 mHz and the first and third TDI
zeros, and within 4e-6 at the second zero. [Measurements](results/sampled-strain-crema.json).

Limits: single runs on one machine, one epoch, white noise. The moving stochastic sky
(`MovingSkyProjector`) keeps its own geometry cache, limited by `max_geometry_bytes`.

## Slurm, HTCondor and Linux packages (TDI-06.5)

### Build and install

```bash
python -m pip install maturin==1.8.7 ziglang==0.13.0
bash scripts/build_packages.sh dist-linux python3.11 python3.12
python3.12 -m venv env
env/bin/pip install --no-deps dist-linux/gw_*.whl dist-linux/lisa_tdi-*.whl dist-linux/lisa_tdi_native-*-cp312-*.whl
env/bin/pip install "numpy>=1.26,<3"
env/bin/python -I scripts/check_installation.py
```

The output directory contains LISA-TDI, its Rust extension for each Python version, the
pinned GW-Core and GW-Constants, and SHA-256 sums. `--no-deps` is needed because the
GW packages are pinned to git revisions: without it, pip would fetch them again.

The check imports the installed packages only, and compares native TDI-2 with the Python
reference. It passes with Python 3.10 to 3.13, and on AlmaLinux 8 (glibc 2.28, the
oldest supported).

### Run on a cluster

`examples/distributed` splits one sampled TDI computation between batch tasks.

```bash
export PYTHON=$PWD/env/bin/python
cd examples/distributed
$PYTHON sampled_tdi.py example run          # or your own links and delays
$PYTHON sampled_tdi.py prepare run --links run/links.f64 --delays run/delays.npz --cadence-s 0.25 --tasks 6
bash slurm.sh run --partition=NAME          # Slurm: job array, then merge
bash htcondor.sh run                        # or HTCondor: DAGMan
```

The result is `run/xyz.f64`. If a task fails, submit the same run again: complete parts
are kept. The merge refuses missing or damaged parts and changed inputs. Resources for
each task are set in the two scripts: 2 cores, 1 GB, 10 minutes with Slurm.

`scripts/check_schedulers.sh` runs this example in a container with a real one-node
Slurm 23.11 or HTCondor 23.4, from the wheels. With both, 6 tasks give a file identical
to that of a single task.

### Limits

- Linux x86_64 only. Packages are built, not published.
- Schedulers were tested on one node with a local disk, not on a cluster or a network
  file system. The run directory must be shared between nodes.
- Only sampled TDI is split by this example. The conda recipe covers the Python package
  alone and was not tested.
