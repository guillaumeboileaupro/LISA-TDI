# SPDX-License-Identifier: GPL-3.0-only
"""Velocity corrections against photon travel times, not frequency formulas.

The oracle solves the travel time of a photon between inertial test masses in
a transverse-traceless harmonic wave, to first order in strain by a complex
step, and differentiates it in time. It knows none of the published terms.
"""
import importlib.util
import os
import unittest

import numpy as np

from lisa_tdi.broadband import SampledStrain, link_strain_response, xyz_strain_response
from lisa_tdi.ephemeris import C_M_S, GeometricDelays, HermiteOrbit
from lisa_tdi.native_broadband import (NativeGeometry, NativeStrain,
    link_velocity_correction_native, xyz_velocity_correction_native)
from lisa_tdi.optical_links import LINKS
from lisa_tdi.plane_wave import PolarizationFrame, _retarded_terms
from lisa_tdi.velocity_response import (VELOCITY_PARTS, link_velocity_correction,
    xyz_velocity_correction)

HAS_NATIVE = importlib.util.find_spec("lisa_tdi_native") is not None
F_HZ, PLUS, CROSS = .012, .8, .6
OMEGA = 2*np.pi*F_HZ
POSITIONS = np.array([[3., 2., 4.], [11., 2., 4.5], [5., 10., 3.]])  # light seconds
# Common and relative velocities, over c, before scaling.
VELOCITIES = np.array([[1., -.6, .5], [.7, -.4, .6], [1.1, -.9, .1]])


def polarization(direction):
    k = np.asarray(direction, float)/np.linalg.norm(direction)
    u = np.cross(k, [.3, -.2, .9])
    u /= np.linalg.norm(u)
    return PolarizationFrame(u, np.cross(k, u), k)


FRAME = polarization([.3, .5, -.7])


def constellation(beta):
    t = np.array([-400., -100., 150., 400.])
    v = beta*VELOCITIES*C_M_S
    states = [(t, p*C_M_S+t[:, None]*w, np.tile(w, (4, 1))) for p, w in zip(POSITIONS, v)]
    return GeometricDelays(tuple(HermiteOrbit(*s) for s in states)), states


def sampled(cls=SampledStrain, step=.05):
    t = np.arange(-250., 250., step)
    phase = OMEGA*t
    h = np.column_stack((PLUS*np.cos(phase), CROSS*np.sin(phase)))
    slope = OMEGA*np.column_stack((-PLUS*np.sin(phase), CROSS*np.cos(phase)))
    return cls(h, start_s=t[0], cadence_s=step, derivatives=slope)


def travel_time_perturbation(link, times, beta, frame):
    """GW part of the light travel time, per unit strain, in seconds."""
    s, r = (int(i)-1 for i in link)
    eps = 1e-30
    plus = np.outer(frame.u, frame.u)-np.outer(frame.v, frame.v)
    cross = np.outer(frame.u, frame.v)+np.outer(frame.v, frame.u)

    def mass(i, t):
        # Free fall: dx/dt = v - h v, integrated along the unperturbed line.
        v = beta*VELOCITIES[i]
        x = POSITIONS[i]+t[:, None]*v
        phase, rate = OMEGA*(t-x @ frame.k), OMEGA*(1-v @ frame.k)
        shift = (PLUS*np.sin(phase)[:, None]*(plus @ v)
                 -CROSS*np.cos(phase)[:, None]*(cross @ v))/rate
        return x-1j*eps*shift

    receive = mass(r, times)
    tau = np.full(len(times), 8., complex)
    for _ in range(60):
        emit = mass(s, times-tau)
        line = receive-emit
        length = np.sqrt(np.sum(line*line, axis=1))
        n = line/length[:, None]
        end = OMEGA*(times-receive @ frame.k)
        start = OMEGA*(times-tau-emit @ frame.k)
        # Mean strain on the straight line, by exact integration of harmonics.
        mean_plus = PLUS*(np.sin(end)-np.sin(start))/(end-start)
        mean_cross = -CROSS*(np.cos(end)-np.cos(start))/(end-start)
        pattern = (mean_plus*np.einsum("ti,ij,tj->t", n, plus, n)
                   +mean_cross*np.einsum("ti,ij,tj->t", n, cross, n))
        tau = length*(1+1j*eps*pattern/2)
    return tau.imag/eps


def derivative(function, t, step=1.):
    """Eighth-order central difference."""
    weights = (4/5, -1/5, 4/105, -1/280)
    return sum(w*(function(t+j*step)-function(t-j*step))
               for j, w in enumerate(weights, 1))/step


class VelocityResponseTests(unittest.TestCase):
    def test_links_match_photon_travel_time(self):
        t = np.linspace(-60., 60., 25)
        strain = sampled()
        remainder = []
        for beta in (1e-3, 1e-4):
            geometry, _ = constellation(beta)
            y0 = link_strain_response(t, geometry=geometry, frame=FRAME, strain=strain).values
            dy = link_velocity_correction(t, geometry=geometry, frame=FRAME, strain=strain).values
            oracle = -np.column_stack([derivative(
                lambda q: travel_time_perturbation(link, q, beta, FRAME), t) for link in LINKS])
            size = abs(oracle-y0).max(axis=0)
            self.assertTrue((size > .1*beta*abs(y0).max(axis=0)).all())
            remainder.append(abs(oracle-y0-dy).max(axis=0))
            self.assertTrue((remainder[-1] < 20*beta*size).all(), remainder[-1]/size)
        # What is left is second order in velocity.
        ratio = remainder[0].max()/remainder[1].max()
        self.assertTrue(80 < ratio < 125, ratio)

    def test_tdi_matches_derivative_of_total_phase(self):
        beta = 1e-4
        geometry, _ = constellation(beta)
        t = np.linspace(-10., 40., 11)
        strain = sampled()
        for generation in (1, 2):
            def phase(times):
                out = np.zeros((len(times), 3))
                for i, sign, q, _, _, _, link in _retarded_terms(times, geometry, generation):
                    out[:, i] -= sign*travel_time_perturbation(link, q, beta, FRAME)
                return out
            arguments = dict(geometry=geometry, frame=FRAME, strain=strain, generation=generation)
            y0 = xyz_strain_response(t, **arguments).values
            dy = xyz_velocity_correction(t, **arguments).values
            oracle = derivative(phase, t)
            size = abs(oracle-y0).max()
            self.assertGreater(size, 1e-5)
            self.assertLess(abs(oracle-y0-dy).max(), 20*beta*size)

    def test_parts_sum_and_common_velocity(self):
        geometry, _ = constellation(1e-4)
        t = np.linspace(-20., 20., 9)
        arguments = dict(geometry=geometry, frame=FRAME, strain=sampled())
        total = link_velocity_correction(t, **arguments).values
        parts = [link_velocity_correction(t, parts=p, **arguments).values for p in VELOCITY_PARTS]
        np.testing.assert_allclose(sum(parts), total, rtol=0, atol=1e-18)
        self.assertTrue(all(abs(p).max() > 1e-7 for p in parts))
        # Without relative velocity only two parts remain.
        times = np.array([-400., -100., 150., 400.])
        w = 1e-4*VELOCITIES[0]*C_M_S
        rigid = GeometricDelays(tuple(HermiteOrbit(times, p*C_M_S+times[:, None]*w,
                                                   np.tile(w, (4, 1))) for p in POSITIONS))
        arguments["geometry"] = rigid
        for part in ("differential", "line_of_sight"):
            y = link_velocity_correction(t, parts=part, **arguments).values
            self.assertLess(abs(y).max(), 1e-16)

    def test_wave_along_a_link_is_finite_and_continuous(self):
        geometry, _ = constellation(1e-4)
        t = np.array([0.])
        tau, _ = geometry.at("12", t)
        n = (geometry.spacecraft[1].state(t)[0]-geometry.spacecraft[0].state(t-tau)[0])[0]
        n /= np.linalg.norm(n)
        strain = sampled()
        y = [link_velocity_correction(t, geometry=geometry, frame=polarization(n+e*np.array([0., 1., 0.])),
                                      strain=strain).values[0, 0] for e in (0., 1e-9, 1e-5)]
        self.assertTrue(np.isfinite(y).all())
        self.assertLess(np.ptp(y), 1e-8)

    def test_mean_strain_and_support(self):
        t = np.arange(-3., 4.)
        cubic = SampledStrain(np.column_stack((t**3-2*t, 2*t*t+3)), start_s=-3, cadence_s=1,
                              derivatives=np.column_stack((3*t*t-2, 4*t)))
        q = np.array([-.02, 0., .9, 1.3, 2.4, 3., 3.1, -3.])
        d = np.array([.03, 1e-13, .2, 1.2, 3.8, 0., .1, .1])
        mean, valid = cubic.mean(q, d)
        np.testing.assert_array_equal(valid, cubic.mean_derivative(q, d)[1])
        p = q-d
        expected = np.column_stack(((q+p)*(q*q+p*p)/4-(q+p), 2*(q*q+q*p+p*p)/3+3))
        np.testing.assert_allclose(mean[valid], expected[valid], rtol=0, atol=2e-14)
        self.assertTrue(np.isnan(mean[~valid]).all())

    def test_invalid_support_and_parts(self):
        geometry, _ = constellation(1e-4)
        arguments = dict(geometry=geometry, frame=FRAME, strain=sampled())
        result = link_velocity_correction([0., 300.], **arguments)
        self.assertTrue(result.valid[0].all() and not result.valid[1].any())
        self.assertTrue(np.isnan(result.values[1]).all())
        for parts in ((), ("boost", "boost"), "doppler"):
            with self.assertRaises(ValueError):
                link_velocity_correction([0.], parts=parts, **arguments)

    def test_native_agrees_with_reference(self):
        if not HAS_NATIVE:
            if os.environ.get("LISA_TDI_REQUIRE_NATIVE") == "1":
                self.fail("native extension required")
            self.skipTest("native extension not installed")
        reference, states = constellation(1e-4)
        native = NativeGeometry(states)
        t = np.append(np.linspace(-60., 60., 41), 300.)
        for parts in (VELOCITY_PARTS, *VELOCITY_PARTS):
            a = dict(frame=FRAME, parts=parts)
            pairs = [(link_velocity_correction(t, geometry=reference, strain=sampled(), **a),
                      link_velocity_correction_native(t, geometry=native, strain=sampled(NativeStrain), workers=3, **a))]
            pairs += [(xyz_velocity_correction(t, geometry=reference, strain=sampled(), generation=g, **a),
                       xyz_velocity_correction_native(t, geometry=native, strain=sampled(NativeStrain), generation=g, **a))
                      for g in (1, 2)]
            for expected, actual in pairs:
                np.testing.assert_array_equal(actual.valid, expected.valid)
                np.testing.assert_allclose(actual.values, expected.values, rtol=0, atol=1e-16)


if __name__ == "__main__":
    unittest.main()
