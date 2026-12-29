# Finite moving Michelson response

## Discretized model

For reception sample t, the existing ordered TDI beam prefix determines the
retarded offset and the derivative of the retarded time. The Rust compiler
accumulates the signed derivative times the centered Lagrange weights into
H[time, tap, output, directed link]. The link order is 12, 21, 13, 31, 23, 32.
AET uses the existing orthonormal XYZ convention. The physical delay is
the encoded nonnegative tap index minus the declared lookahead. Samples are
on the original reception time grid; the input includes exact prehistory
and posthistory. No wrapping, padding or stationary approximation of H.

The native GW-Core covariance consumes these taps plus stationary real
six-link lag covariances R[h,a,b] = E[x_a(t)x_b(t+h)]. It accounts for the
actual window, detrending, real Fourier coordinates, segment overlap and
cross-channel terms, and evaluates the finite real Gaussian likelihood.
The projection is exact for this discrete model, not an exact continuous
interpolation or a complete physical LISA noise or sky model.

## Qualification criteria

- Affine directed light times at 4 s cadence, off-grid stencils, both
  generations and bases. Independent direct polynomial weights and
  explicit path order; compare to the existing sampled Python oracle.
- Full overlapping-window covariance and NLL compared against an explicitly
  formed dense affine operator and correlated AR(1) link lag model.
- Static nonreciprocal exact Fourier transfer, absolute complex error on
  f/fs = 0.005..0.1, degree 3, 15, 31; this is a limited band, not a
  guarantee at Nyquist or at arbitrary near-null frequencies.
- Reject unsupported units/epochs and insufficient work or numeric buffers.

The compiler is serial and allocates a dense time-by-tap map. The binding
bounds the plan and its packed copy; the caller owns the delay table and
its conversion to native vectors is outside that numeric buffer budget.
The downstream covariance uses a separate work and memory budget. Large
observations require block/sparse or matrix-free scaling studies. Physical
ESA CReMA multi-epoch covariance, test-mass/laser/clock topology, and
calibrated stochastic sky models are not qualified by this fixture.
