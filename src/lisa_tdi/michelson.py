# SPDX-License-Identifier: GPL-3.0-only
"""First/second generation Michelson observables on moving directed links.

Receiver-to-emitter path traversal; input measurement labels are
sender-receiver. The positive X2 path is 131212131; the negative is
121313121. No laser locking, ranging, clock or intermediate-bench model.
"""
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .optical_links import LINKS
from .retarded import Delays, fractional_samples


class Measurement(str, Enum):
    PHASE = "phase_cycles"
    FRACTIONAL_FREQUENCY = "fractional_frequency"


def michelson_paths(center: int, generation: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Paths ordered from final receiver backwards in time."""
    if type(center) is not int or center not in (1, 2, 3):
        raise ValueError("central spacecraft must be 1, 2 or 3")
    if type(generation) is not int or generation not in (1, 2):
        raise ValueError("generation must be 1 or 2")
    nxt = center % 3 + 1
    prev = (center+1) % 3 + 1
    branches = (prev,nxt) if generation == 1 else (prev,nxt,nxt,prev)
    opposite = (nxt,prev) if generation == 1 else (nxt,prev,prev,nxt)
    def path(seq):
        return (center,)+tuple(v for arm in seq for v in (arm,center))
    return path(branches), path(opposite)


def path_links(path: tuple[int, ...]) -> tuple[str, ...]:
    """Convert reception-first spacecraft path to ordered sender-receiver links."""
    links = tuple(f"{sender}{receiver}" for receiver,sender in zip(path,path[1:]))
    if len(links) < 1 or any(link not in LINKS for link in links):
        raise ValueError("invalid connected spacecraft path")
    return links


@dataclass(frozen=True)
class MichelsonResult:
    time_s: np.ndarray
    xyz: np.ndarray
    valid: np.ndarray
    observable: Measurement
    generation: int


def michelson_xyz(samples: np.ndarray, *, start_s: float, cadence_s: float,
                  delays: Delays, generation: int, observable: Measurement,
                  degree: int = 15) -> MichelsonResult:
    """Apply the noncommuting delay polynomial to six measured link records.

    samples has shape (N,6), ordered as LINKS. Input phase is in cycles or
    normalized fractional frequency relative to a common carrier. All times
    use the delay model's local coordinate epoch. Frequency uses weighted
    retardation, phase uses unweighted retardation. Validity is per channel.
    Delay table must support every queried prefix, including pre-record
    times. No transient samples are included as zeros.
    """
    raw = np.asarray(samples)
    if np.iscomplexobj(raw):
        raise ValueError("real link measurements required")
    x = np.asarray(raw, dtype=float)
    if (x.ndim != 2 or x.shape[1] != 6 or not np.isfinite(x).all()
            or type(degree) is not int or degree < 3 or degree > 31 or degree%2 != 1
            or len(x) <= degree or not np.isfinite(start_s)
            or not np.isfinite(cadence_s) or cadence_s <= 0
            or not isinstance(observable, Measurement)):
        raise ValueError("invalid sampled link measurements")
    n = len(x)
    indices = np.arange(n, dtype=float)
    t = start_s+cadence_s*indices
    if not np.all(np.diff(t) > 0):
        raise ValueError("sample time resolution lost; use a local epoch")
    xyz = np.zeros((n,3))
    valid = np.ones((n,3), dtype=bool)
    # Cache only the current prefix, exploiting prefix sharing within each
    # beam; evaluate the original measurement exactly once at the final time.
    for i in range(3):
        for sign,path in zip((1,-1), michelson_paths(i+1, generation)):
            offset = np.zeros(n)
            jac = np.ones(n)
            for k,link in enumerate(path_links(path)):
                value, ok = fractional_samples(x[:, LINKS.index(link)],
                                               indices-offset/cadence_s, degree=degree)
                if observable is Measurement.FRACTIONAL_FREQUENCY:
                    value = jac*value
                xyz[:,i] += sign*np.where(ok,value,0.)
                valid[:,i] &= ok
                if k+1 < len(path)-1:
                    tau,rate = delays.at(link,t-offset)
                    if not np.all(np.isfinite(tau) & (tau > 0)
                                  & np.isfinite(rate) & (rate < 1)):
                        raise ValueError("invalid delay along path")
                    offset += tau
                    jac *= 1-rate
    xyz[~valid] = np.nan
    return MichelsonResult(t,xyz,valid,observable,generation)


def static_michelson_transfer(frequency_hz: np.ndarray, light_times_s: np.ndarray, *, generation: int) -> np.ndarray:
    """Exact static, possibly nonreciprocal, six-link transfer, W[f,XYZ,link].

    This is the stationary Fourier representation of the same path
    polynomial, not a local PSD model for flexing arms.
    """
    f = np.asarray(frequency_hz, dtype=float)
    tau = np.asarray(light_times_s, dtype=float)
    if (f.ndim != 1 or not np.all(np.isfinite(f) & (f >= 0))
            or tau.shape != (6,) or not np.all(np.isfinite(tau) & (tau > 0))):
        raise ValueError("invalid static frequencies or directed delays")
    # Commuting static round-trip operators factor exactly. Avoid direct
    # subtraction of nearly equal exponentials at low frequencies.
    if type(generation) is not int or generation not in (1,2):
        raise ValueError("generation must be 1 or 2")
    out = np.zeros((len(f),3,6), dtype=complex)
    omega = -2j*np.pi*f
    for i in range(3):
        center = i+1
        nxt = center%3+1
        prev = (center+1)%3+1
        p_in,p_out = LINKS.index(f"{prev}{center}"),LINKS.index(f"{center}{prev}")
        n_in,n_out = LINKS.index(f"{nxt}{center}"),LINKS.index(f"{center}{nxt}")
        a,b = tau[p_in]+tau[p_out],tau[n_in]+tau[n_out]
        p_factor = -np.expm1(omega*b)
        n_factor = np.expm1(omega*a)
        if generation == 2:
            extra = -np.expm1(omega*(a+b))
            p_factor *= extra
            n_factor *= extra
        out[:,i,p_in] = p_factor
        out[:,i,p_out] = p_factor*np.exp(omega*tau[p_in])
        out[:,i,n_in] = n_factor
        out[:,i,n_out] = n_factor*np.exp(omega*tau[n_in])
    if not np.isfinite(out).all():
        raise ValueError("static transfer outside floating-point range")
    return out
