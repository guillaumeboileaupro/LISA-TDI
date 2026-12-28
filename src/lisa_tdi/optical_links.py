# SPDX-License-Identifier: GPL-3.0-only
"""Static equal-arm Michelson transfer for additive optical link noise."""

import numpy as np

from gw_core.contracts import FrequencyAxis
from gw_core.spectral_matrix import SpectralMatrix


LINKS = ("12", "21", "13", "31", "23", "32")


def optical_xyz_transfer(axis: FrequencyAxis, light_time_s: float) -> np.ndarray:
    """Map directed links (sender, receiver) to X, Y, Z on a frequency grid.

    D = exp(-2 pi i f L/c),
    X = (1-D^2)(y31 + D y13 - y21 - D y12).
    Y and Z are the cyclic permutations. Each link is an additive
    normalized path-length optical noise measurement, not an individual
    proof-mass acceleration or a complete laser measurement equation.
    The returned shape is (frequency, 3, 6).
    """
    if not isinstance(axis, FrequencyAxis):
        raise ValueError("expected FrequencyAxis")
    if not np.isfinite(light_time_s) or light_time_s <= 0:
        raise ValueError("light time must be positive and finite")
    with np.errstate(over="ignore", invalid="ignore"):
        phase = -2j * np.pi * np.asarray(axis.frequencies_hz) * light_time_s
    if not np.isfinite(phase).all() or np.any(np.abs(phase.imag) > np.finfo(float).max / 2):
        raise ValueError("delay phase outside floating-point range")
    d = np.exp(phase)
    n = len(d)
    zero = np.zeros(n, dtype=complex)
    one = np.ones(n, dtype=complex)
    rows = np.stack((
        np.stack((-d, -one, d, one, zero, zero), axis=1),
        np.stack((one, d, zero, zero, -d, -one), axis=1),
        np.stack((zero, zero, -one, -d, one, d), axis=1),
    ), axis=1)
    return -np.expm1(2 * phase)[:, None, None] * rows


def optical_xyz_covariance(links: SpectralMatrix, light_time_s: float) -> SpectralMatrix:
    """Propagate a six-link optical CSD as W(f) C(f) W(f)^H."""
    if (links.channels != LINKS
            or links.amplitude_unit != "normalized_path_length"):
        raise ValueError("expected ordered optical normalized path-length links")
    transform = optical_xyz_transfer(links.frequencies, light_time_s)
    values = transform @ links.values @ transform.conj().swapaxes(1, 2)
    return SpectralMatrix(links.frequencies, ("X", "Y", "Z"),
                          links.amplitude_unit, values)
