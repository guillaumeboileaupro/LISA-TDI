# SPDX-License-Identifier: GPL-3.0-only
"""Independent draws of an unpolarized anisotropic Gaussian sky.

Directions carry fractions of the total strain power instead of solid
angles, so the frozen and moving sky projectors apply unchanged. The source
intensity is an input: no astrophysical population is modelled here.
"""
import numpy as np

from .sky_response import SkyQuadrature
from .stochastic_sky import IsotropicSkyDraws

# Third spawn-key word: separate from the isotropic sky and noise streams.
_ANISOTROPIC_DOMAIN = 0xA150C1E5


def _rotation():
    # Galactic pole and longitude of the celestial pole, J2000, in degrees.
    ra, dec, lon = np.radians([192.85948, 27.12825, 122.93192])
    pole = np.array([np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)])
    north = np.array([0., 0., 1.])-np.sin(dec)*pole
    north /= np.linalg.norm(north)
    side = np.cross(pole, north)
    x = np.cos(lon)*north-np.sin(lon)*side
    out = np.column_stack((x, np.cross(pole, x), pole))
    out.setflags(write=False)
    return out


GALACTIC_TO_EQUATORIAL = _rotation()


def power_weighted_sky(directions, power) -> SkyQuadrature:
    """Sky whose weights are 4 pi times each direction's power fraction.

    directions are unit vectors towards the sources, in the ephemeris axes;
    waves propagate the opposite way. power is the relative strain power of
    each cell, solid angle included. Directions without power are dropped.
    """
    n, p = np.asarray(directions), np.asarray(power)
    if (np.iscomplexobj(n) or np.iscomplexobj(p) or n.ndim != 2 or n.shape[1:] != (3,)
            or p.shape != (len(n),) or not np.isfinite(n).all() or not np.isfinite(p).all()
            or np.any(p < 0) or not p.any()
            or not np.allclose(np.sum(n*n, axis=1), 1, rtol=0, atol=1e-12)):
        raise ValueError("expected unit source directions and nonnegative power")
    k, p = -n[p > 0].astype(float), p[p > 0]/p.sum()
    axis = np.eye(3)[np.argmin(abs(k), axis=1)]
    u = np.cross(axis, k)
    u /= np.linalg.norm(u, axis=1)[:, None]
    return SkyQuadrature(k, u, np.cross(k, u), 4*np.pi*p)


class AnisotropicSkyDraws(IsotropicSkyDraws):
    """Same normalization as the isotropic draws, with power-weighted nodes."""

    def _identity(self, realization_id, node):
        base = super()._identity(realization_id, node)
        return np.random.SeedSequence(base.entropy, spawn_key=base.spawn_key+(_ANISOTROPIC_DOMAIN,))

    def manifest(self, realization_id):
        return {**super().manifest(realization_id), "schema": "lisa-anisotropic-sky-latent-v1",
                "rng": "NumPy PCG64/SeedSequence(root, realization_id, node, anisotropic domain)",
                "node_psd_fraction": "power fraction/2 per polarization"}
