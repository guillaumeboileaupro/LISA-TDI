# SPDX-License-Identifier: GPL-3.0-only
"""Sky-averaged response approximation used in the 2021 foreground study."""
from math import isfinite, pi


def foreground_study_2021_response(frequency_hz: float, arm_light_time_s: float) -> float:
    """Return R(f) as written in Eq. (25) of arXiv:2105.04283v2.

    Eq. (24) and the A/E signal equation use 3*H0^2/(4*pi^2*f^3)
    times this response and Omega. For the one-sided total strain PSD
    3*H0^2/(2*pi^2*f^3)*Omega, use R/2 as the projection power.
    This is a cited approximation, not a general TDI response solver.
    """
    if not all(isfinite(x) and x > 0 for x in (frequency_hz,arm_light_time_s)):
        raise ValueError("frequency and arm light time must be positive and finite")
    phase = 2*pi*frequency_hz*arm_light_time_s
    if not isfinite(phase):
        raise ValueError("phase must be finite")
    # Equivalent inverse form avoids overflow for large phases.
    if phase > 1:
        return 0.3/(0.6+(1/phase)**2)
    return 0.3*phase**2/(1+0.6*phase**2)
