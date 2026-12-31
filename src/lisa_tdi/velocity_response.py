# SPDX-License-Identifier: GPL-3.0-only
"""First-order spacecraft-velocity corrections to the GW response.

Terms of van der Steen et al., arXiv:2509.10038v3, Eq. (39), linear in strain
and in v/c. They are corrections to the GW frequency shift of one link, added
to the leading-order response of broadband.py. They are not the delay-rate
Jacobians 1-d(tau)/dt of the TDI chain, which that response already has.

With n the sender-receiver direction, k the propagation, b_s and b_r the
velocities over c at emission and reception, d = b_r-b_s, and y0 the
leading-order link response, the published terms are regrouped into parts that
stay finite when k and n are parallel:

- boost: (n.b_s - k.b_r) y0
- differential: -(1/2) [d.(n-k)/(1-k.n)] n.h(emission).n
- line_of_sight: -d_perp.H.n - (1/2) [d_perp.k/(1-k.n)] n.H.n, with H the mean
  strain along the link and d_perp the part of d normal to n
- spacecraft: b_r.h(reception).n - b_s.h(emission).n

The published redshift and point-ahead terms are boost plus differential.
"""
import numpy as np

from .broadband import SampledStrain, StrainResponse
from .ephemeris import C_M_S
from .optical_links import LINKS
from .plane_wave import _inputs, _link_geometry, _retarded_terms

VELOCITY_PARTS = ("boost", "differential", "line_of_sight", "spacecraft")


def _selection(parts):
    chosen = (parts,) if isinstance(parts, str) else tuple(parts)
    if not chosen or len(set(chosen)) != len(chosen) or not set(chosen) <= set(VELOCITY_PARTS):
        raise ValueError(f"expected distinct parts among {VELOCITY_PARTS}")
    return [name in chosen for name in VELOCITY_PARTS]


def _dot(a, b):
    return np.sum(a*b, axis=-1)


def _link(t, geometry, frame, strain, link, tau, selection):
    s, r = (int(i)-1 for i in link)
    position, n = _link_geometry(t, geometry, link, tau)
    receiver = geometry.spacecraft[r].state(t)[1]/C_M_S
    emitter = geometry.spacecraft[s].state(t-tau)[1]/C_M_S
    relative = receiver-emitter
    nk = n-frame.k
    closing = _dot(nk, nk)/2  # 1-k.n without cancellation
    delta = tau*closing
    right = t-(position @ frame.k)/C_M_S
    slope, valid = strain.mean_derivative(right, delta)
    mean, _ = strain.mean(right, delta)
    at_receiver, _ = strain.mean(right, 0.)
    # The clip only absorbs rounding: valid already requires this support.
    at_emitter, _ = strain.mean(np.maximum(right-delta, strain.start_s), 0.)
    nu, nv = n @ frame.u, n @ frame.v

    def quadratic(h):
        return (nu**2-nv**2)*h[:, 0]+2*nu*nv*h[:, 1]

    def bilinear(a, h):
        au, av = a @ frame.u, a @ frame.v
        return h[:, 0]*(au*nu-av*nv)+h[:, 1]*(au*nv+av*nu)

    def ratio(x):
        return np.divide(x, closing, out=np.zeros_like(x), where=closing > 0)

    across = relative-_dot(relative, n)[:, None]*n
    terms = (-(_dot(n, emitter)-receiver @ frame.k)*tau/2*quadratic(slope),
             -ratio(_dot(relative, nk))/2*quadratic(at_emitter),
             -bilinear(across, mean)-ratio(across @ frame.k)/2*quadratic(mean),
             bilinear(receiver, at_receiver)-bilinear(emitter, at_emitter))
    return sum(term for term, keep in zip(terms, selection) if keep), valid


def link_velocity_correction(times_s, *, geometry, frame, strain, parts=VELOCITY_PARTS):
    """O(v/c) part of the six links, to add to link_strain_response."""
    t, _ = _inputs(times_s, 0, geometry, frame)
    if not isinstance(strain, SampledStrain):
        raise ValueError("expected SampledStrain")
    selection = _selection(parts)
    y = np.empty((len(t), 6))
    valid = np.empty(y.shape, dtype=bool)
    for i, link in enumerate(LINKS):
        tau, _ = geometry.at(link, t)
        y[:, i], valid[:, i] = _link(t, geometry, frame, strain, link, tau, selection)
    y[~valid] = np.nan
    return StrainResponse(y, valid, LINKS)


def xyz_velocity_correction(times_s, *, geometry, frame, strain, generation,
                            parts=VELOCITY_PARTS):
    """O(v/c) part of XYZ, to add to xyz_strain_response.

    Each link correction goes through the TDI chain with the same retarded
    times and delay-rate Jacobians as the leading-order response.
    """
    t, _ = _inputs(times_s, 0, geometry, frame)
    if not isinstance(strain, SampledStrain):
        raise ValueError("expected SampledStrain")
    selection = _selection(parts)
    y = np.zeros((len(t), 3))
    valid = np.ones(y.shape, dtype=bool)
    for i, sign, q, _, tau, jac, link in _retarded_terms(t, geometry, generation):
        term, supported = _link(q, geometry, frame, strain, link, tau, selection)
        valid[:, i] &= supported
        y[:, i] += sign*jac*np.where(supported, term, 0.)
    y[~valid] = np.nan
    return StrainResponse(y, valid, ("X", "Y", "Z"))
