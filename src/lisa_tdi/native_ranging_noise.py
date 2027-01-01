# SPDX-License-Identifier: GPL-3.0-only
"""Explicit Rust form of ranging_laser_csd, with bounded memory."""
import numpy as np

from .ranging_noise import _delays, _frequencies, _project, _psd
from .spectral_secondary import _LOCKS

# Nodes together, and products of nodes and output frequencies together.
BLOCK_NODES = 4096
BLOCK_PRODUCTS = 2**18


def ranging_laser_csd_native(frequencies_hz,light_times_s,ranging_psd,laser_psd,*,nyquist_hz,nodes,
        locking=None,generation=2,channels=("A","E","T"),workers=1):
    """Same contract as ranging_laser_csd; no fallback if Rust is missing.

    The two spectra are called several times, on parts of the frequency grid.
    Blocks and workers do not change any bit of the result.
    """
    from lisa_tdi_native import NativeRangingLaser
    f = _frequencies(frequencies_hz)
    _delays(light_times_s)
    if not (np.isfinite(nyquist_hz) and nyquist_hz > 0) or type(nodes) is not int or nodes < 2:
        raise ValueError("positive Nyquist frequency and at least two nodes required")
    if f.max() > nyquist_hz:
        raise ValueError("output frequency above the Nyquist frequency")
    if type(workers) is not int or not 1 <= workers <= 256:
        raise ValueError("between 1 and 256 workers required")
    channels = tuple(channels)
    if channels not in (("A","E","T"),("X","Y","Z")):
        raise ValueError("expected XYZ or AET channels")
    model = NativeRangingLaser(np.asarray(light_times_s,dtype=float).tolist(),
                               [_LOCKS[b] for b in locking.beams] if locking else [0]*6,generation)
    step = 2*nyquist_hz/nodes
    sums = np.zeros((len(f),model.width))
    for a in range(0,nodes,BLOCK_NODES):
        g = -nyquist_hz+(np.arange(a,min(a+BLOCK_NODES,nodes))+.5)*step
        table = model.nodes(g,np.ascontiguousarray(_psd(laser_psd(abs(g)),(len(g),6))),workers)
        size = max(1,BLOCK_PRODUCTS//len(g))
        for b in range(0,len(f),size):
            offset = abs(f[b:b+size,None]-g)
            inside = offset <= nyquist_hz
            noise = _psd(ranging_psd(np.where(inside,offset,0.)),(*offset.shape,6))*inside[...,None]
            model.accumulate(table,noise,sums[b:b+size],workers)
    out = np.empty((len(f),9,2))
    model.csd(f,step,sums,out)
    return _project((out[...,0]+1j*out[...,1]).reshape(-1,3,3),channels)
