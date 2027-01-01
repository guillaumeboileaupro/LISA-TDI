# Orbit frames, time scales and relativistic delays (TDI-03.2e)

The other pilots read three-day ESA CReMA 2.0 files in Sun-centred EME2000 axes
and solve a flat-space light cone. This page measures what that leaves out.
`src/lisa_tdi/relativistic.py` is a Python reference at order 1/c^2: barycentric
states, Shapiro delay, spacecraft proper times and pseudoranges between clocks.
`scripts/orbit_convention_pilot.py` covers one year from 2038-01-01 TCB.

## Agreement with LISA Orbits

LISA Orbits 3.1.0 reads its own hourly ESA files (`esa-trailing` 2.0.1); the local
model reads the same files the same way.

| Quantity | Largest difference (s) |
|---|---:|
| Light time with Shapiro delay | 3.7e-11 |
| Clock, proper time minus TCB | 9.4e-11 |
| Pseudorange | 3.7e-11 |

The two sides differ in method: Hermite interpolation, solved light cone and
Gauss-Legendre clocks here; splines and a series expansion there. The Shapiro
delay is 1.63e-7 to 1.65e-7 s. Clocks set together on day 0 make pseudoranges and
light times differ by up to 1.6 ms within the year.

## Heliocentric origin

LISA Orbits and the other local pilots take the Sun-centred positions as
barycentric. Adding the Sun's motion (Astropy built-in ephemeris) gives:

| Change over the year (s) | Largest | Variation |
|---|---:|---:|
| Light time | 4.1e-7 | 3.2e-7 |
| Pseudorange, Sun only in the clocks | 3.2e-7 | 1.3e-7 |
| Pseudorange, with planets and their tides | 3.2e-7 | 8.9e-10 |

Light times depend on the frame. What clocks measure does not: only a constant is
left, set by zeroing both clocks at one coordinate time. Getting this from two
different calculations is an independent check of the pseudorange model.

- **Wave arrival time:** the Sun is 3.8 to 3.9 light seconds from the barycentre
  and moves by 1.5 light seconds in the year. After fitting a constant offset, up
  to 0.77 s is left, or 4.9e-3 rad at 1 mHz. Sources given in barycentric time
  need barycentric states, from `barycentric()`.
- **Velocity terms:** the Sun moves at 15 m/s, 2000 times slower than the
  spacecraft, so the corrections of TDI-03.2d hardly change.
- **EME2000 to ICRS:** the frame bias is 1.1e-7 rad, 5.6e-5 light seconds at 1 au.
  It rotates all positions together and leaves light times unchanged.

## Time scale of the files

ESA publishes the same trajectory in TCB and TDB. The time labels agree within
5e-7 s, the rounding of the TCB labels. The positions and velocities are the same
numbers in both, although TCB lengths should be larger by 1/(1-L_B). In the hourly
TCB files the slope of the positions is smaller than the velocities by 1.550520e-8,
which is L_B. The lengths are therefore TDB-compatible.

`tcb_compatible()` rescales them. Light times grow by 1.3e-7 s (39 m), constant
within 1.5e-9 s over the year.

## Three-day sampling

| Three-day minus hourly states, same trajectory | Median | Largest |
|---|---:|---:|
| Position (m) | 51 | 179 |
| Light time (s) | 4.7e-9 | 4.9e-8 |

Both files agree within 0.8 m at shared epochs. Rescaling does not reduce the
difference between them, and the hourly CReMA positions and velocities disagree
with each other by up to 2.5e-3 m/s (one local check over the whole files), so which file is closer to the true
trajectory is not known. Light-time rates differ by at most 7.8e-13.

## Native light times, clocks and pseudoranges (TDI-06.2)

`lisa_tdi.native_relativistic` is the Rust form of the same model. It also gives the
rate of the light time, which the Python reference lacks, and `tabulate` returns
delays ready for the sampled and spectral TDI kernels.

| One year, hourly (8761 times, six links) | Result |
|---|---:|
| Light time and pseudorange minus Python reference, maximum | 2.1e-13 s |
| Light time and pseudorange minus LISA Orbits, maximum | 3.7e-11 s |
| Proper clock minus LISA Orbits, maximum | 9.4e-11 s |
| Python, light times and pseudoranges | 1.66 s |
| Rust, one worker | 0.22 s |

The comparison with LISA Orbits uses 731 times. Positions of 1.5e11 m are rounded to
3e-5 m, so 1e-13 s is the precision of both backends. Output is the same bit for bit
with four workers. In tests, rates match finite differences of the reference to 2e-17.

## Limits

- The native rate leaves out the drift of the emitter-motion factor, estimated below
  1e-18. Pseudoranges have no native rate.

- One trajectory and one year. No measured pseudorange, ground tracking or
  onboard clock noise.
- The built-in Sun position is good to a few kilometres; no JPL ephemeris is used.
- The existing pilots still use Sun-centred, unscaled states. TDI kernels take any
  geometry, so transformed states can be passed to them.

## Reproduce

```bash
python -m pip install -r requirements-pilot.txt -r requirements-reference.txt -e ".[spectral]"
python scripts/orbit_convention_pilot.py THREE_DAY TDB HOURLY SIMULATOR
```

The workflow downloads the four sets of files from the pinned ESA commit; their
SHA-256 sums are in the script. [Measurements](results/orbit-conventions-crema.json).
