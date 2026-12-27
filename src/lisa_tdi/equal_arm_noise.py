# SPDX-License-Identifier: GPL-3.0-only
"""Equal-arm stationary symmetric noise reference, not a moving-arm TDI solver."""
from dataclasses import dataclass
from math import cos, isfinite, pi, sin


@dataclass(frozen=True)
class SymmetricNoisePSD:
    xyz_auto: float
    xyz_cross: float
    ae: float
    t: float


def symmetric_noise_psd(frequency_hz: float, arm_light_time_s: float,
                        position_psd: float, integrated_acceleration_psd: float) -> SymmetricNoisePSD:
    """Evaluate equal-arm XYZ covariance and orthonormal A/E/T eigenvalues.

    Input terms are normalized path-length one-sided PSDs (Hz^-1).
    The arm light time is one-way. Phase x=2*pi*f*L/c.
    Equal component levels and symmetric real cross spectra are assumed.
    Eq. (36)-(37), Boileau et al., arXiv:2105.04283v2.
    """
    if not all(isfinite(x) and x > 0 for x in (frequency_hz, arm_light_time_s)):
        raise ValueError("frequency and arm light time must be positive and finite")
    if not all(isfinite(x) and x >= 0 for x in (position_psd, integrated_acceleration_psd)):
        raise ValueError("component PSDs must be nonnegative and finite")
    phase = 2*pi*frequency_hz*arm_light_time_s
    if not isfinite(phase):
        raise ValueError("phase must be finite")
    c = cos(phase)
    transfer = 4*sin(phase)**2
    s, a = position_psd, integrated_acceleration_psd
    # Compute channel eigenvalues without subtracting nearly equal spectra.
    one_minus_c = 2*sin(phase/2)**2
    auto = transfer*(4*s+8*(1+c*c)*a)
    cross = -transfer*c*(2*s+8*a)
    ae = transfer*((4+2*c)*s+8*(1+c+c*c)*a)
    t = transfer*(4*one_minus_c*s+8*one_minus_c**2*a)
    if not all(isfinite(x) for x in (auto,cross,ae,t)):
        raise ValueError("channel PSD outside floating-point range")
    return SymmetricNoisePSD(auto,cross,ae,t)
