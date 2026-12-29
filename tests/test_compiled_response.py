# SPDX-License-Identifier: GPL-3.0-only
"""Independent qualification of the finite six-link moving response."""
import importlib.util
import os
import unittest
from dataclasses import replace

import numpy as np
from gw_core.contracts import SampleAxis
from gw_core.periodogram import Observable
from gw_core.spectral_provenance import EmpiricalSampling
from gw_core.stationary_fourier import FourierGeometry
from gw_core.time_varying_fourier import (
    TimeVaryingFourierContract, apply_sampled_response,
    observe_time_varying_fourier, time_varying_fourier_model,
)
from lisa_tdi.compiled_response import compile_michelson_response
from lisa_tdi.michelson import Measurement, michelson_xyz, static_michelson_transfer
from lisa_tdi.retarded import TabulatedDelays

HAS_NATIVE = all(importlib.util.find_spec(m) is not None
                 for m in ("lisa_tdi_native", "gw_rust_native"))
BUDGET = dict(max_working_bytes=32_000_000, max_terms=100_000_000)
XYZ = ("X", "Y", "Z")
AET = ("A", "E", "T")
BASIS = np.array([[2., -1., -1.], [0., -1., 1.], [1., 1., 1.]])/np.sqrt([6., 2., 3.])[:, None]
TAU = np.array([8.11, 8.21, 8.41, 8.31, 8.51, 8.61])
RATE = 1e-4*np.array([1., 2., -3., -1., 2., -2.])


def observation(channels=XYZ):
    g = FourierGeometry(EmpiricalSampling(SampleAxis(.25, 16), 8, 4, 3, 0,
                                         "hann", True), (1, 3))
    return TimeVaryingFourierContract(g, channels, Observable.FRACTIONAL_FREQUENCY,
                tuple(f"fixture-{c}" for c in channels), "local-4s", 20, "Gaussian test")


def table(rate):
    knots = np.array([-200., 1000.])
    return TabulatedDelays(knots, TAU+knots[:, None]*rate, np.tile(rate, (2, 1)))


def compile_fixture(o, rate=RATE, generation=2, degree=15, **kw):
    caps = dict(max_working_bytes=32_000_000, max_tap_terms=1_000_000)
    caps.update(kw)
    return compile_michelson_response(o, table(rate), grid_zero_s=0.,
            generation=generation, degree=degree,
            latent_stationary_assumption_id="stationary correlated link fixture", **caps)


def independent_affine_operator(p, rate):
    """Explicit beams, affine delay composition and product Lagrange basis.

    Independent of the native path compiler and its barycentric weights.
    """
    c = p.contract
    n = c.observation.geometry.used_samples
    length = c.latent_samples
    op = np.zeros((n, 3, length, 6))
    # Receiver-first X/Y/Z paths; link indices in 12,21,13,31,23,32 order.
    beams = (((3, 2, 1, 0), (1, 0, 3, 2)),
             ((0, 1, 5, 4), (5, 4, 0, 1)),
             ((4, 5, 2, 3), (2, 3, 4, 5)))
    for t in range(n):
        reception = p.reception_start_s+t*p.cadence_s
        for row, (positive, negative) in enumerate(beams):
            if p.generation == 2:
                positive, negative = positive+negative, negative+positive
            for sign, beam in ((1., positive), (-1., negative)):
                q = reception
                jac = 1.
                for link in beam:
                    relative = (q-reception)/p.cadence_s
                    x = t+p.prehistory_samples+relative
                    if x == round(x):
                        op[t, row, int(round(x)), link] += sign*jac
                    else:
                        start = int(np.floor(x))-p.interpolation_degree//2
                        nodes = np.arange(start, start+p.interpolation_degree+1)
                        for j in nodes:
                            others = nodes[nodes != j]
                            op[t, row, j, link] += sign*jac*np.prod((x-others)/(j-others))
                    q = (1.-rate[link])*q-TAU[link]
                    jac *= 1.-rate[link]
    if c.observation.channels == AET:
        op = np.einsum("ab,tbkl->takl", BASIS, op)
    return op.reshape(n*3, length*6)


def fourier_operator(o):
    n = o.geometry.sampling.segment_samples
    w = .5-.5*np.cos(2*np.pi*np.arange(n)/n)
    w /= np.linalg.norm(w)
    rows = []
    for segment, channel, k, part in o.row_labels:
        v = w*np.exp(-2j*np.pi*k*np.arange(n)/n)
        v = v.real if part == "real" else v.imag
        a = np.zeros((o.geometry.used_samples, 3))
        start = segment*(n-o.geometry.sampling.overlap_samples)
        a[start:start+n, o.channels.index(channel)] = v-v.mean()
        rows.append(a.ravel())
    return np.asarray(rows)


class CompiledResponseTests(unittest.TestCase):
    def setUp(self):
        if not HAS_NATIVE:
            if os.environ.get("LISA_TDI_REQUIRE_NATIVE") == "1":
                self.fail("both pinned native kernels required")
            self.skipTest("native kernels not installed")

    def test_moving_generation_and_basis_parity(self):
        for generation in (1, 2):
            for channels in (XYZ, AET):
                p = compile_fixture(observation(channels), generation=generation)
                c = p.contract
                self.assertGreater(p.prehistory_samples, 0)
                self.assertGreater(c.lookahead_samples, 0)
                self.assertEqual(c.latent_first_sample_index, 20-p.prehistory_samples)
                self.assertEqual(c.latent_stop_sample_index, 36+c.lookahead_samples)
                self.assertFalse(p.values.flags.writeable)
                self.assertEqual(p.values.shape, c.response_shape)
                self.assertEqual(p.contract.response_id,
                                 compile_fixture(observation(channels), generation=generation).contract.response_id)
                x = np.random.default_rng(42).standard_normal(c.latent_shape)
                y = apply_sampled_response(x, p.values, c, **BUDGET)
                ref = michelson_xyz(x, start_s=p.reception_start_s-p.prehistory_samples*p.cadence_s,
                        cadence_s=p.cadence_s, delays=table(RATE), generation=generation,
                        observable=Measurement.FRACTIONAL_FREQUENCY, degree=15)
                used = slice(p.prehistory_samples, p.prehistory_samples+16)
                self.assertTrue(ref.valid[used].all())
                expected = ref.xyz[used]
                if channels == AET:
                    expected = expected@BASIS.T
                np.testing.assert_allclose(y, expected, rtol=0, atol=2e-13)
                op = independent_affine_operator(p, RATE)
                np.testing.assert_allclose(y.ravel(), op@x.ravel(), rtol=0, atol=2e-13)
                print(f"moving TDI-{generation} {channels}: pre={p.prehistory_samples}, "
                      f"post={c.lookahead_samples}, max_abs={np.max(abs(y-expected)):.3e}")

    def test_full_cross_segment_covariance_and_likelihood(self):
        p = compile_fixture(observation(AET))
        c = p.contract
        # A positive-definite multichannel stationary Gaussian AR(1) fixture.
        link_cov = (np.eye(6)+.15*np.ones((6, 6)))*1e-40
        lag = .65**np.arange(c.latent_samples)[:, None, None]*link_cov
        delta = abs(np.arange(c.latent_samples)[:, None]-np.arange(c.latent_samples))
        covariance = np.kron(.65**delta, link_cov)
        b = fourier_operator(c.observation)@independent_affine_operator(p, RATE)
        expected = b@covariance@b.T
        model = time_varying_fourier_model(lag, p.values, c, model_id="affine fixture", **BUDGET)
        sd = np.sqrt(np.diag(expected))
        norm = expected/sd[:, None]/sd[None, :]
        got = model.covariance/sd[:, None]/sd[None, :]
        np.testing.assert_allclose(got, norm, rtol=2e-12, atol=2e-12)
        x = np.random.default_rng(4).multivariate_normal(np.zeros(c.latent_samples*6),
                                                        covariance/1e-40)*1e-20
        y = apply_sampled_response(x.reshape(c.latent_shape), p.values, c, **BUDGET)
        obs = observe_time_varying_fourier(y, c.observation, **BUDGET)
        z = b@x/sd
        ref = .5*(len(z)*np.log(2*np.pi)+2*np.log(sd).sum()+np.linalg.slogdet(norm)[1]
                  + z@np.linalg.solve(norm, z))
        np.testing.assert_allclose(obs.coefficients/sd, z, atol=2e-12, rtol=2e-12)
        actual = obs.nll(model, **BUDGET)
        self.assertAlmostEqual(actual, ref, delta=1e-8)
        print(f"covariance dimension={len(sd)}, max_normalized_abs={np.max(abs(got-norm)):.3e}, "
              f"NLL_abs={abs(actual-ref):.3e}, correlation_condition={np.linalg.cond(norm):.3e}")

    def test_static_interpolation_error_band_and_primitive_contract(self):
        f = np.linspace(.005, .1, 24)/4.
        exact = static_michelson_transfer(f, TAU, generation=2)
        errors = []
        for degree in (3, 15, 31):
            p = compile_fixture(observation(), rate=np.zeros(6), degree=degree)
            d = np.asarray(p.contract.physical_delays)*p.cadence_s
            got = np.einsum("fd,doa->foa", np.exp(-2j*np.pi*f[:, None]*d), p.values[0])
            errors.append(np.max(abs(got-exact)))
        self.assertLess(errors[1], 1e-5)
        self.assertLess(errors[2], errors[1]*.01)
        print(f"static band f/fs=0.005..0.1: absolute errors by degree 3,15,31: {errors}")
        with self.assertRaises(MemoryError):
            compile_fixture(observation(), max_working_bytes=32)
        with self.assertRaises(ValueError):
            compile_fixture(observation(), max_tap_terms=1)
        with self.assertRaises(ValueError):
            compile_fixture(replace(observation(), observable=Observable.STRAIN))
        with self.assertRaises(ValueError):
            compile_fixture(replace(observation(), first_sample_index=1000))


if __name__ == "__main__":
    unittest.main()
