# SPDX-License-Identifier: GPL-3.0-only
import dataclasses
import importlib.util
import os
import unittest

import numpy as np

from gw_core.contracts import SampleAxis
from gw_core.periodogram import Observable
from gw_core.spectral_provenance import EmpiricalSampling
from gw_core.stationary_fourier import FourierGeometry
from gw_core.time_varying_fourier import TimeVaryingFourierContract, observe_time_varying_fourier
from lisa_tdi.channel_basis import xyz_to_aet_matrix
from lisa_tdi.michelson import static_michelson_transfer
from lisa_tdi.mixture import (MovingSecondaryProjector, ObservationComponent, ObservationMixture,
    SecondaryNoiseDraws, cross_power_std, gaussian_divergence)
from lisa_tdi.optical_links import LINKS
from lisa_tdi.retarded import TabulatedDelays

HAS_NATIVE = all(importlib.util.find_spec(m) for m in ("lisa_tdi_native", "gw_rust_native"))
AXIS = SampleAxis(.5, 64)
LIGHT = np.array([8.1, 8.3, 8.2, 8.5, 8.05, 8.4])


def draws(seed=11, start=-128., n=256):
    f = np.fft.rfftfreq(n, 1.)
    psd = np.zeros((len(f), 12))
    band = (f >= .01) & (f <= .12)
    psd[band] = 1e-40*(1+np.arange(12))*(1+(f[band, None]/.03)**2)
    return SecondaryNoiseDraws(SampleAxis(1., n), start, psd, seed)


def delays(moving=False):
    rate = np.array([1., -2., 1.5, .7, -1.2, .4])*1e-6 if moving else np.zeros(6)
    t = np.array([-200., 200.])
    return TabulatedDelays(t, LIGHT+t[:, None]*rate, np.tile(rate, (2, 1)))


def projector(d=None, **changes):
    options = dict(delays=delays(), observation_axis=AXIS, observation_start_s=0.,
                   generation=2, max_operator_bytes=10**8)
    return MovingSecondaryProjector(d or draws(), **{**options, **changes})


def contract(first=0, calibration="fixture"):
    geometry = FourierGeometry(EmpiricalSampling(AXIS, 32, 16, 3, 0, "hann", True), (2, 3, 4))
    return TimeVaryingFourierContract(geometry, ("A", "E", "T"), Observable.FRACTIONAL_FREQUENCY,
        (calibration,)*3, "mixture-fixture", first, "zero-mean Gaussian fixture")


def component(name, seed, *, schema="fixture", obs=None, realization=0):
    x = np.random.default_rng(seed).normal(size=(64, 3))
    return ObservationComponent(name, obs or contract(), x,
        dict(schema=schema, root_seed=seed, realization_id=realization))


class DrawTests(unittest.TestCase):
    def test_reproducible_separate_streams_and_normalization(self):
        d = draws()
        np.testing.assert_array_equal(d.draw_fourier(3), d.draw_fourier(3))
        self.assertFalse(np.array_equal(d.draw_fourier(3), d.draw_fourier(4)))
        # Same root and realization as sky node 0: a different stream.
        sky = np.random.Generator(np.random.PCG64(np.random.SeedSequence(11, spawn_key=(3, 0))))
        ours = d.draw_fourier(3)[d.active[0]]/np.sqrt(d.driver_psd[d.active[0]]*64)
        z = sky.standard_normal(d.driver_psd.shape)[d.active[0]]
        self.assertGreater(np.min(abs(ours.real-z)), 1e-6)
        power = np.mean([abs(d.draw_fourier(r)[d.active])**2 for r in range(400)], axis=0)
        ratio = power/(d.driver_psd[d.active]*256/2)
        self.assertLess(abs(ratio.mean()-1), 5/np.sqrt(400*ratio.size))
        self.assertEqual(d.manifest(1), d.manifest(1))
        self.assertNotEqual(d.manifest(1), d.manifest(2))

    def test_invalid_input(self):
        d = draws()
        for bad in (-1, 2**32, 1.):
            with self.assertRaises(ValueError):
                d.draw_fourier(bad)
        psd = d.driver_psd.copy()
        psd[0] = 1.
        with self.assertRaises(ValueError):
            SecondaryNoiseDraws(d.sample_axis, 0., psd, 1)


class ProjectorTests(unittest.TestCase):
    def test_static_operator_matches_analytic_transfer(self):
        d = draws()
        p = projector(d)
        f = d.frequencies_hz[d.active]
        w = static_michelson_transfer(f, LIGHT, generation=2)
        reverse = [LINKS.index(x[::-1]) for x in LINKS]
        tm = w.copy()
        for i, r in enumerate(reverse):
            tm[:, :, r] += w[:, :, i]*np.exp(-2j*np.pi*f*LIGHT[i])[:, None]
        expected = np.concatenate((w, tm), axis=2)
        carrier = np.exp(2j*np.pi*(p.times_s[:, None]-d.start_s)*f)
        np.testing.assert_allclose(p.operator, carrier[:, None, :, None]*expected.swapaxes(0, 1),
                                   rtol=0, atol=2e-12)

    def test_support_budget_and_nyquist(self):
        with self.assertRaisesRegex(ValueError, "cover"):
            projector(draws(start=-10.))
        with self.assertRaises(MemoryError):
            projector(max_operator_bytes=10)
        with self.assertRaisesRegex(ValueError, "Nyquist"):
            projector(observation_axis=SampleAxis(.2, 20))

    @unittest.skipIf(not HAS_NATIVE, "native extensions not installed")
    def test_moving_covariance_matches_native_kernel(self):
        from lisa_tdi.spectral_secondary import spectral_secondary_model
        d, table, obs = draws(), delays(True), contract()
        p = projector(d, delays=table)
        budget = dict(max_working_bytes=10**8, max_terms=10**9)
        model = spectral_secondary_model(obs, table, d.frequencies_hz[d.active], d.integrated_weights,
            grid_zero_s=0., generation=2, model_id="fixture", spectral_measure_id="latent grid", **budget)
        aet = np.einsum("ij,tjfa->tifa", xyz_to_aet_matrix(), p.operator)*np.sqrt(d.integrated_weights)
        columns = [observe_time_varying_fourier(np.ascontiguousarray(part[:, :, k, a]), obs, **budget).coefficients
                   for part in (aet.real, aet.imag) for k in range(aet.shape[2]) for a in range(12)]
        b = np.array(columns).T
        scale = np.sqrt(np.diag(model.covariance))
        error = (b@b.T-model.covariance)/scale/scale[:, None]
        self.assertLess(np.max(abs(error)), 1e-9)


class MixtureTests(unittest.TestCase):
    def test_exact_sum_and_manifest(self):
        s, n = component("sgwb", 1), component("noise", 2)
        mix = ObservationMixture((s, n))
        np.testing.assert_array_equal(mix.samples, s.samples+n.samples)
        record = mix.manifest()
        self.assertEqual([c["name"] for c in record["components"]], ["sgwb", "noise"])
        self.assertEqual(record["components"][1]["latent"]["root_seed"], 2)
        self.assertFalse(mix.samples.flags.writeable)

    def test_incompatible_components(self):
        s = component("sgwb", 1)
        for other, message in ((component("noise", 2, obs=contract(1)), "time grid"),
                               (component("noise", 2, obs=contract(calibration="other")), "calibration"),
                               (component("sgwb", 2), "unique"), (component("noise", 1), "stream")):
            with self.assertRaisesRegex(ValueError, message):
                ObservationMixture((s, other))
        with self.assertRaises(ValueError):
            ObservationMixture(())
        with self.assertRaises(ValueError):
            dataclasses.replace(s, manifest={"schema": "x"})

    def test_cross_power_and_divergence(self):
        rng = np.random.default_rng(5)
        a, b = (x@x.T for x in rng.normal(size=(2, 4, 6)))
        x, y = (np.linalg.cholesky(c)@rng.normal(size=(4, 100000)) for c in (a, b))
        cross = 2*np.sum(x[:3]*y[:3], axis=0)
        self.assertAlmostEqual(np.std(cross)/cross_power_std(a, b, [0, 1, 2]), 1, delta=.02)
        self.assertEqual(gaussian_divergence(a, a), 0.)
        direct = .5*(np.trace(np.linalg.solve(b, a))-4+np.linalg.slogdet(b)[1]-np.linalg.slogdet(a)[1])
        self.assertAlmostEqual(gaussian_divergence(a, b)/direct, 1, places=10)
        self.assertAlmostEqual(gaussian_divergence(a, a*(1+1e-6))/1e-12, 1, places=4)
        with self.assertRaises(np.linalg.LinAlgError):
            gaussian_divergence(a, -a)


class NativeAvailability(unittest.TestCase):
    def test_required_native(self):
        if os.environ.get("LISA_TDI_REQUIRE_NATIVE") == "1":
            self.assertTrue(HAS_NATIVE)


if __name__ == "__main__":
    unittest.main()
