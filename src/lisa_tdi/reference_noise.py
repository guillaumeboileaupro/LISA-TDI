# SPDX-License-Identifier: GPL-3.0-only
"""Symmetric TDI-1 normalized path-length noise on an explicit reference grid."""
import numpy as np
from gw_core.contracts import FrequencyAxis
from gw_core.spectral_matrix import SpectralMatrix
from .equal_arm_noise import symmetric_noise_psd


def reference_aet_noise(frequencies: FrequencyAxis, arm_light_time_s,
                        optical_psd, integrated_acceleration_psd):
    """Apply the historical symmetric noise transfer to supplied PSD arrays.

    No generation-2, time-dependent or inter-link cross-covariance claim.
    """
    f = frequencies.frequencies_hz
    s, a = np.asarray(optical_psd), np.asarray(integrated_acceleration_psd)
    if s.shape != (len(f),) or a.shape != s.shape or np.iscomplexobj(s) or np.iscomplexobj(a):
        raise ValueError("PSD arrays must be real and match frequency axis")
    result = []
    for freq, optical, acceleration in zip(f, s, a, strict=True):
        p = symmetric_noise_psd(freq, arm_light_time_s, optical, acceleration)
        result.append(np.diag([p.ae, p.ae, p.t]))
    return SpectralMatrix(frequencies, ("A", "E", "T"), "normalized path length", np.array(result))
