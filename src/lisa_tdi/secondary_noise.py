# SPDX-License-Identifier: GPL-3.0-only
"""Static equal-arm TDI secondary-noise transfer, fractional frequency only."""
import numpy as np

from gw_core.spectral_matrix import SpectralMatrix

from .optical_links import LINKS, optical_xyz_transfer


def secondary_xyz_covariance(links: SpectralMatrix, light_time_s: float, *,
                             generation: int) -> SpectralMatrix:
    """Propagate six calibrated fractional-frequency link CSDs to XYZ.

    generation=1 uses the static Michelson transfer X. generation=2 uses
    the equal-arm, commuting-delay X1=(1-D^4) X convention, not a moving-
    arm second-generation implementation. No strain calibration implied.
    """
    if (links.channels != LINKS
            or links.amplitude_unit != "fractional_frequency"):
        raise ValueError("expected ordered fractional-frequency link measurements")
    if type(generation) is not int or generation not in (1, 2):
        raise ValueError("generation must be 1 or 2")
    transform = optical_xyz_transfer(links.frequencies, light_time_s)
    if generation == 2:
        f = np.asarray(links.frequencies.frequencies_hz)
        factor = -np.expm1(-8j*np.pi*f*light_time_s)
        transform = factor[:, None, None] * transform
    values = transform @ links.values @ transform.conj().swapaxes(1, 2)
    return SpectralMatrix(links.frequencies, ("X", "Y", "Z"),
                          links.amplitude_unit, values)
