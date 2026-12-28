# Finite-arm plane-wave response qualification

## Physical convention and scope

The leading-order fractional-frequency link response follows Eq. (5) of
the [LISA GW Response model](https://lisa-simulation.pages.in2p3.fr/gw-response/model.html),
with DDPC receiver-first indices reversed into this repository's
sender-receiver labels. The wave propagates along k: strain is specified
at the coordinate origin with phase exp(+2 pi i f (t-k.x/c)). A supplied
right-handed frame (u,v,k) defines e_plus=uu-vv, e_cross=uv+vu.
The receiver at t and emitter at t-tau define the directed n;
the response to each unit harmonic is

```text
delta = tau * (1-k.n)
y = (n.e.n)/2 * (exp(i omega (t-tau-k.x_emit/c))
                 - exp(i omega (t-k.x_receive/c))) / (1-k.n)
  = -i pi f tau (n.e.n) sinc(f delta)
       exp(i omega (t-k.x_receive/c-delta/2))
```

Here sinc(x)=sin(pi*x)/(pi*x). The second expression removes the
collinear removable singularity and uses |n-k|^2/2 to evaluate
1-k.n. The output is dimensionless fractional-frequency per unit
strain amplitude, not displacement or strain calibration. The
complex response includes the carrier as well as phase from the
ephemeris origin. Physical real data are Re(y @ h) with complex strain
amplitudes h=(h_plus,h_cross).

The XYZ response uses the full noncommuting retarded path in each
generation and the fractional-frequency chain Jacobian. Every term is
evaluated analytically at its retarded reception time; no link-data
interpolation is used in this reference. The sampled implementation
is independently compared to it. The exact geometric light cone
used here is in SUN/EME2000 coordinates; no SSB conversion, relativistic
timing, onboard frequency convention, or physical velocity-dependent
GW terms are included. See van der Steen et al.,
[arXiv:2509.10038v3](https://arxiv.org/abs/2509.10038v3) for the latter.
The application of the delay Jacobian does not substitute for those
physical corrections.

## Evidence

Six deterministic tests verify the endpoint equation, static unequal-arm
Fourier transfer for both generations, collinear/zero-frequency limits,
source-origin translation phase, moving retarded sampled-versus-analytic
TDI plus mixed-link closure, and invalid input/support rejection.
The fixture is an analytic linear-motion ephemeris. The independent
static endpoint calculation and Fourier path transfer use distinct
algebra; the moving analytic/sampled comparison shares the same
light-time and leading-order response model.

The optional pilot reads the same checksum-pinned ESA CReMA 2.0
state vectors as [moving-arm qualification](MOVING_ARM_VALIDATION.md),
and independently seeded reduced TM/OMS and laser noise. Two directional
harmonics at 3.7 and 24.3 mHz with explicit complex strain and
polarization frames are propagated through TDI-2. 16,384 samples
at 2 Hz, 16,260 jointly valid after interpolation support cuts.

| Metric | Local result |
| --- | --- |
| Sampled versus direct relative RMS, XYZ | 6.20e-14, 5.93e-14, 7.08e-14 |
| Signal A/E/T RMS | 9.06e-21, 6.65e-21, 4.68e-22 |
| Noise A/E/T RMS | 1.59e-20, 1.58e-20, 2.51e-20 |
| Mixed complex CSD relative Frobenius closure | 2.38e-16 |
| Pilot elapsed time and peak RSS | 14.0 s, 53.1 MiB |

Discrete Parseval closure is asserted for signal-only, noise-only and
mixed records. The mixed CSD includes the **finite-realization** cross
terms from an independent DFT, not simply the sum of two empirical
periodograms. Synthetic moving-link tests also verify linear
superposition before TDI. The first harmonic's instantaneous
polarization-summed T response power varies from approximately 1.4e-9
to 4.8e-7 across four orbital epochs; this illustrates nonzero signal
and changing response, not an isotropic SGWB transfer or a leakage
forecast. No claim is made that T is a physical null.

```bash
python -m pip install -r requirements-pilot.txt -e ".[spectral]"
python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/moving_arm_signal_pilot.py /path/to/esa/oem
```

The numerical record is in `docs/results/moving_arm_signal_pilot.json`.
No external orbit or generated time series is committed. A future
independent simulator comparison, broadband waveform interpolation,
velocity-dependent response and sky quadrature/segment CSD convergence
are tracked in TODO.md.
