# SPDX-License-Identifier: GPL-3.0-only
"""Six eta links from sampled SCI, REF and TMI carrier measurements.

Inputs are receiver-first MOSAs, as in LISA Instrument and LISA-Noise. Outputs
are the sender-receiver LINKS expected by michelson_xyz. Python reference.
"""
import numpy as np

from .optical_links import LINKS
from .retarded import fractional_samples

MOSAS = ("12","21","13","31","23","32")
_CYCLIC = ("12","23","31")


def _adjacent(mosa):
    return mosa[0]+next(s for s in "123" if s not in mosa)


def eta_links(sci, ref, tmi, *, start_s, cadence_s, delays, degree=15):
    """Remove optical-bench motion and three of the six lasers.

    Each input has shape (N,6), ordered as MOSAS, in fractional frequency and
    with the sign of the simulator: incoming minus local beam. Delayed terms
    carry the Doppler factor 1-d'. Returns eta (N,6), ordered as LINKS, and its
    validity; samples whose interpolation leaves the record are NaN.
    """
    raw = [np.asarray(x) for x in (sci,ref,tmi)]
    if (any(np.iscomplexobj(x) or x.ndim != 2 or x.shape[1] != 6 or x.shape != raw[0].shape
            or not np.isfinite(x).all() for x in raw)
            or not np.isfinite(start_s) or not np.isfinite(cadence_s) or cadence_s <= 0
            or type(degree) is not int or not 3 <= degree <= 31 or degree % 2 != 1
            or len(raw[0]) <= degree):
        raise ValueError("invalid sampled carrier measurements")
    sci,ref,tmi = (x.astype(float) for x in raw)
    column = {m:i for i,m in enumerate(MOSAS)}
    index = np.arange(len(sci))
    times = start_s+cadence_s*index
    eta = np.empty_like(sci)
    valid = np.empty(sci.shape,dtype=bool)
    for k,link in enumerate(LINKS):
        here = link[::-1]
        i,j,a = column[here],column[link],column[_adjacent(here)]
        local = sci[:,i]+(ref[:,i]-tmi[:,i])/2
        remote = (ref[:,j]-tmi[:,j])/2
        if here in _CYCLIC:
            remote = remote+(ref[:,j]-ref[:,column[_adjacent(link)]])/2
        else:
            local = local+(ref[:,a]-ref[:,i])/2
        tau,rate = delays.at(link,times)
        value,ok = fractional_samples(remote,-tau/cadence_s,base=index,degree=degree)
        eta[:,k] = np.where(ok,local+(1-rate)*value,np.nan)
        valid[:,k] = ok
    return eta,valid
