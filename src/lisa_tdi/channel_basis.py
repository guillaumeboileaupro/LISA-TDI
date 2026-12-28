# SPDX-License-Identifier: GPL-3.0-only
"""Explicit orthonormal XYZ/AET covariance transformations."""
import numpy as np

from gw_core.spectral_matrix import SpectralMatrix


def xyz_to_aet_matrix() -> np.ndarray:
    """A=(2X-Y-Z)/sqrt(6), E=(Z-Y)/sqrt(2), T=(X+Y+Z)/sqrt(3)."""
    return np.array([[2, -1, -1], [0, -1, 1], [1, 1, 1]]) / (
        np.sqrt([6, 2, 3])[:, None]
    )


def xyz_to_aet(spectrum: SpectralMatrix) -> SpectralMatrix:
    """Transform any compatible XYZ CSD, including unequal complex noise."""
    if spectrum.channels != ("X", "Y", "Z"):
        raise ValueError("expected ordered XYZ channels")
    return spectrum.project(xyz_to_aet_matrix(), ("A", "E", "T"))


def aet_to_xyz(spectrum: SpectralMatrix) -> SpectralMatrix:
    """Inverse of this specific orthonormal AET convention."""
    if spectrum.channels != ("A", "E", "T"):
        raise ValueError("expected ordered AET channels")
    return spectrum.project(xyz_to_aet_matrix().T, ("X", "Y", "Z"))
