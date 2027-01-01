# SPDX-License-Identifier: GPL-3.0-only
"""Clock noise removed from sampled Michelson TDI with the sideband beatnotes.

Each spacecraft samples its beatnotes with its own clock. The clock rate noise
q_i couples to a beatnote through its frequency. Sidebands give
r_ij = D q_j - q_i on every link; along a TDI beam these differences replace
each clock by the clock of the first spacecraft, which cancels between the
beams. This is the sampled form of the spectral kernel in spectral_secondary.

Arrays are receiver-first MOSAS columns in fractional frequency, with the
signs of LISA Instrument: distant minus local beam. Delays may be measured
pseudoranges; times are then the clock times of the receiver. Python reference.
"""
import numpy as np

from .intermediary import MOSAS, _CYCLIC, _adjacent
from .michelson import michelson_paths, path_links
from .optical_links import LINKS
from .retarded import fractional_samples, retarded_chain

_COLUMN = {m: i for i, m in enumerate(MOSAS)}


def _records(arrays, start_s, cadence_s, degree):
    raw = [np.asarray(x) for x in arrays]
    if (any(np.iscomplexobj(x) or x.ndim != 2 or x.shape[1] != 6 or x.shape != raw[0].shape
            or not np.isfinite(x).all() for x in raw)
            or not np.isfinite(start_s) or not np.isfinite(cadence_s) or cadence_s <= 0
            or type(degree) is not int or not 3 <= degree <= 31 or degree % 2 != 1
            or len(raw[0]) <= degree):
        raise ValueError("expected finite (sample, MOSA) records, a cadence and an odd degree")
    return [x.astype(float) for x in raw]


def _modulation(ratios):
    m = np.asarray(ratios)
    if m.shape != (6,) or np.iscomplexobj(m) or not np.isfinite(m).all() or np.any(m <= 0):
        raise ValueError("six positive modulation ratios required")
    return m.astype(float)


def differential_clocks(sci, ref, sci_sb, ref_sb, modulation_ratios, *, start_s, cadence_s,
                        delays, degree=15):
    """r = D q_sender - q_receiver for the six LINKS, and its validity.

    modulation_ratios: modulation over nominal optical frequency, by MOSA. On
    the MOSAs 13, 21 and 32, the REF sidebands replace their modulation noise by
    that of 12, 23 and 31. Readout and remaining modulation noise are kept in r.
    """
    sci, ref, sci_sb, ref_sb = _records((sci, ref, sci_sb, ref_sb), start_s, cadence_s, degree)
    m = _modulation(modulation_ratios)
    n = len(sci)
    index = np.arange(n)
    times = start_s+cadence_s*index
    local = {mosa[0]: ref_sb[:, _COLUMN[mosa]]-ref[:, _COLUMN[mosa]] for mosa in _CYCLIC}
    out, valid = np.empty((n, 6)), np.ones((n, 6), dtype=bool)
    for k, link in enumerate(LINKS):
        here = link[::-1]
        value = sci_sb[:, _COLUMN[here]]-sci[:, _COLUMN[here]]
        if here not in _CYCLIC:
            value = value+local[here[0]]
        if link not in _CYCLIC:
            tau, rate = delays.at(link, times)
            remote, ok = fractional_samples(local[link[0]], -tau/cadence_s, base=index, degree=degree)
            value = np.where(ok, value-(1-rate)*remote, np.nan)
            valid[:, k] = ok
        out[:, k] = value/m[_COLUMN[link]]
    return out, valid


def eta_clock_gains(sci_gain, ref_gain, tmi_gain):
    """Coefficients of q_receiver and D q_sender in each eta link, by LINKS.

    Gains are signed beatnote frequencies over the nominal optical frequency,
    as recorded by the local clock: shape (6,) or (sample, 6), by MOSA.
    """
    a, b, c = (np.asarray(x, dtype=float) for x in (sci_gain, ref_gain, tmi_gain))
    if a.shape[-1:] != (6,) or b.shape != a.shape or c.shape != a.shape or not all(
            np.isfinite(x).all() for x in (a, b, c)):
        raise ValueError("expected finite gains for six MOSAs")
    near, far = np.empty_like(a), np.empty_like(a)
    for k, link in enumerate(LINKS):
        here = link[::-1]
        i, j = _COLUMN[here], _COLUMN[link]
        near[..., k] = -a[..., i]-(b[..., i]-c[..., i])/2
        far[..., k] = -(b[..., j]-c[..., j])/2
        if here in _CYCLIC:
            far[..., k] -= (b[..., j]-b[..., _COLUMN[_adjacent(link)]])/2
        else:
            near[..., k] -= (b[..., _COLUMN[_adjacent(here)]]-b[..., i])/2
    return near, far


def michelson_clock_noise(clocks, near, far, *, start_s, cadence_s, delays, generation, degree=15):
    """Clock noise of sampled X, Y, Z in fractional frequency; subtract it.

    clocks comes from differential_clocks; near and far from eta_clock_gains,
    shape (sample, 6) or (6,). Step m of a beam carries r_m times the sum of
    the clock couplings still ahead of it. Gains follow the retarded times by
    linear interpolation. Returns (N, 3) values, NaN where support is missing.
    """
    x = np.asarray(clocks)
    if (x.ndim != 2 or x.shape[1] != 6 or np.iscomplexobj(x) or len(x) <= degree
            or type(degree) is not int or not 3 <= degree <= 31 or degree % 2 != 1
            or not np.isfinite(start_s) or not np.isfinite(cadence_s) or cadence_s <= 0):
        raise ValueError("expected (sample, LINKS) differential clocks")
    n = len(x)
    near, far = (np.asarray(g, dtype=float) for g in (near, far))
    if near.shape not in ((6,), (n, 6)) or far.shape != near.shape or not (
            np.isfinite(near).all() and np.isfinite(far).all()):
        raise ValueError("expected finite gains on the same samples")
    index = np.arange(n)
    times = start_s+cadence_s*index
    usable = np.isfinite(x)
    inside = np.flatnonzero(usable.all(axis=1))
    if not len(inside) or not usable[inside[0]:inside[-1]+1].all():
        raise ValueError("differential clocks need one contiguous valid range")
    first, last = inside[0], inside[-1]+1
    out = np.zeros((n, 3))

    def gain(g, k, delay):
        return g[k] if g.ndim == 1 else np.interp(times-delay, times, g[:, k])
    for row in range(3):
        for sign, path in zip((1, -1), michelson_paths(row+1, generation)):
            chain = path_links(path)
            steps = [retarded_chain(delays, times, chain[:k]) for k in range(len(chain)+1)]
            ahead = np.zeros(n)
            for k in reversed(range(len(chain))):
                link = LINKS.index(chain[k])
                ahead = ahead+gain(far, link, steps[k+1][0])
                delay, jacobian = steps[k]
                value, ok = fractional_samples(x[first:last, link], -delay/cadence_s,
                                               base=index-first, degree=degree)
                out[:, row] += sign*np.where(ok, jacobian*value, np.nan)*ahead
                # The receiver clock of step k lies ahead of every earlier step.
                ahead = ahead+gain(near, link, delay)
    return out
