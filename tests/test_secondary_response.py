# SPDX-License-Identifier: GPL-3.0-only
"""Independent affine and stationary frequency oracles for the reduced noise model."""
import unittest
import os

import numpy as np

from gw_core.time_varying_fourier import apply_sampled_response, time_varying_fourier_model
from lisa_tdi.compiled_response import compile_secondary_response, SECONDARY_CHANNELS
from lisa_tdi.michelson import static_michelson_transfer
from test_compiled_response import (HAS_NATIVE, XYZ, AET, BASIS, TAU, RATE,
                                    observation, table, compile_fixture, fourier_operator)

BUDGET = dict(max_working_bytes=64_000_000, max_terms=200_000_000)
REVERSE = [1, 0, 3, 2, 5, 4]
BEAMS = (((3, 2, 1, 0), (1, 0, 3, 2)),
         ((0, 1, 5, 4), (5, 4, 0, 1)),
         ((4, 5, 2, 3), (2, 3, 4, 5)))


def compile_secondary(channels=AET, generation=2, degree=15, rate=RATE, **kw):
    caps = dict(max_working_bytes=32_000_000, max_tap_terms=1_000_000)
    caps.update(kw)
    return compile_secondary_response(observation(channels), table(rate), grid_zero_s=0.,
            generation=generation, degree=degree,
            latent_stationary_assumption_id="independent primitive Gaussian drivers", **caps)


def affine_secondary_operator(p, rate):
    """Independent affine emission times and direct product interpolation.

    The opposite TM is evaluated at the next retarded time, not interpolated
    first onto a six-link record. The same latent index appears in all beams.
    """
    c = p.contract
    n = c.observation.geometry.used_samples
    length = c.latent_samples
    op = np.zeros((n, 3, length, 12))
    for t in range(n):
        reception = p.reception_start_s+t*p.cadence_s
        for row, (positive, negative) in enumerate(BEAMS):
            if p.generation == 2:
                positive, negative = positive+negative, negative+positive
            for sign, beam in ((1., positive), (-1., negative)):
                q, jac = reception, 1.
                for link in beam:
                    nxt = (1.-rate[link])*q-TAU[link]
                    next_jac = jac*(1.-rate[link])
                    for driver, epoch, weight in ((link, q, jac), (6+link, q, jac),
                                                    (6+REVERSE[link], nxt, next_jac)):
                        x = t+p.prehistory_samples+(epoch-reception)/p.cadence_s
                        if x == round(x):
                            op[t, row, int(round(x)), driver] += sign*weight
                            continue
                        start = int(np.floor(x))-p.interpolation_degree//2
                        nodes = np.arange(start, start+p.interpolation_degree+1)
                        for j in nodes:
                            others = nodes[nodes != j]
                            op[t, row, j, driver] += sign*weight*np.prod((x-others)/(j-others))
                    q, jac = nxt, next_jac
    if c.observation.channels == AET:
        op = np.einsum("ab,tbkl->takl", BASIS, op)
    return op.reshape(n*3, length*12)


class SecondaryResponseTests(unittest.TestCase):
    def setUp(self):
        if not HAS_NATIVE:
            if os.environ.get("LISA_TDI_REQUIRE_NATIVE") == "1":
                self.fail("both native kernels required")
            self.skipTest("native kernels not installed")

    def test_affine_generations_and_bases(self):
        for gen in (1, 2):
            for channels in (XYZ, AET):
                p = compile_secondary(channels, generation=gen)
                c = p.contract
                self.assertEqual(c.latent_channels, SECONDARY_CHANNELS)
                self.assertEqual(len(c.latent_channels), 12)
                self.assertFalse(p.values.flags.writeable)
                # Compare isolated OMS with the existing calibrated link map.
                link = compile_fixture(observation(channels), generation=gen)
                self.assertGreaterEqual(p.prehistory_samples, link.prehistory_samples)
                self.assertEqual(c.lookahead_samples, link.contract.lookahead_samples)
                self.assertNotEqual(c.response_id, link.contract.response_id)
                oms = p.values[..., :6]
                np.testing.assert_array_equal(oms[:, :link.values.shape[1]], link.values)
                np.testing.assert_array_equal(oms[:, link.values.shape[1]:], 0.)
                x = np.random.default_rng(42).standard_normal(c.latent_shape)
                expected = affine_secondary_operator(p, RATE)@x.ravel()
                actual = apply_sampled_response(x, p.values, c, **BUDGET)
                np.testing.assert_allclose(actual.ravel(), expected, rtol=0, atol=4e-13)
                print(f"secondary TDI-{gen} {channels}: pre={p.prehistory_samples}, "
                      f"post={c.lookahead_samples}, max_abs={np.max(abs(actual.ravel()-expected)):.3e}")

    def test_full_primitive_covariance(self):
        p = compile_secondary()
        c = p.contract
        scales = np.linspace(1., 2., 12)*1e-20
        rho = np.linspace(.15, .75, 12)
        h = np.arange(c.latent_samples)
        lags = np.zeros(c.lag_shape)
        lags[:, np.arange(12), np.arange(12)] = rho**h[:, None]*scales**2
        delta = abs(h[:, None]-h[None, :])
        dense = np.zeros((c.latent_samples,12,c.latent_samples,12))
        for a in range(12):
            dense[:,a,:,a] = lags[delta,a,a]
        b = fourier_operator(c.observation)@affine_secondary_operator(p, RATE)
        expected = b@dense.reshape(c.latent_samples*12,-1)@b.T
        got = time_varying_fourier_model(lags,p.values,c,model_id="independent primitive AR(1)",**BUDGET)
        sd = np.sqrt(np.diag(expected))
        diff = (got.covariance-expected)/sd[:,None]/sd[None,:]
        self.assertLess(np.max(abs(diff)), 2e-12)
        print(f"secondary covariance dimension={len(sd)}, max_normalized_abs={np.max(abs(diff)):.3e}")

    def test_static_exact_secondary_transfer_and_budget(self):
        f = np.linspace(.005,.1,24)/4.
        for gen in (1,2):
            p = compile_secondary(XYZ,generation=gen,degree=15,rate=np.zeros(6))
            d = np.asarray(p.contract.physical_delays)*p.cadence_s
            got = np.einsum("fd,doa->foa",np.exp(-2j*np.pi*f[:,None]*d),p.values[0])
            w = static_michelson_transfer(f,TAU,generation=gen)
            tm = w.copy()
            tm[:,:,REVERSE] += w*np.exp(-2j*np.pi*f[:,None,None]*TAU[None,None,:])
            expected = np.concatenate((w,tm),axis=-1)
            np.testing.assert_allclose(got,expected,rtol=0,atol=2e-8)
        with self.assertRaises(MemoryError):
            compile_secondary(max_working_bytes=32)
        with self.assertRaises(ValueError):
            compile_secondary(max_tap_terms=1)


if __name__ == "__main__":
    unittest.main()
