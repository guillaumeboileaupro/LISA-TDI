# SPDX-License-Identifier: GPL-3.0-only
"""Noise left in TDI by random errors of the measured light times.

The processing delays x by d + n(t) instead of d. To first order in the
ranging noise n, one delay then adds -d/dt [n(t) (D x)(t)]: a product of two
noises, which no linear response to independent drivers can describe. Its
spectrum is the convolution of the ranging and laser spectra.

Light times are constant here. Arm motion changes these spectra only by the
arm speed over c. Frequencies are one-sided and units are fractional
frequency; results are cross-spectral densities, to be added to the other
noise as an independent part. The product is not Gaussian, so a Gaussian
likelihood built on its covariance is an approximation.
"""
import numpy as np

from .channel_basis import xyz_to_aet_matrix
from .michelson import michelson_paths, path_links
from .optical_links import LINKS

MOSAS = ("12","21","13","31","23","32")
RETAINED = ("12","23","31")


def _adjacent(a):
    return a[0]+next(s for s in "123" if s not in a)


def _steps(generation):
    """[(row, sign, MOSAs of the beam, position)] of every processing delay."""
    return [(row,sign,tuple(l[::-1] for l in path_links(path)),n)
            for row in range(3) for sign,path in zip((1,-1),michelson_paths(row+1,generation))
            for n in range(4*generation)]


def _delays(light_times_s):
    tau = np.asarray(light_times_s,dtype=float)
    if tau.shape != (6,) or not np.isfinite(tau).all() or tau.min() <= 0:
        raise ValueError("six positive light times required, ordered as LINKS")
    return {a:tau[LINKS.index(a[::-1])] for a in MOSAS}


def _tails(emitted,local,received,d,steps):
    """Signal delayed by each step: its own emission terms, then later links."""
    out = []
    for _,_,beam,n in steps:
        y,delay = emitted[beam[n]],1.
        for a in beam[n+1:]:
            y = y+delay*(local[a]+d[a]*(received[a]+emitted[a]))
            delay = delay*d[a]
        out.append(d[beam[n]]*y)
    return np.array(out)


def _laser_tails(f,d_s,locking,steps):
    """(step, frequency, laser) for unit noise of each laser in MOSA order.

    Locked lasers copy their source, so only lasers on a cavity contribute.
    """
    d = {a:np.exp(-2j*np.pi*f*d_s[a])[:,None] for a in MOSAS}
    beams = dict(zip(MOSAS,locking.beams if locking else ("cavity",)*6))

    def laser(a):
        if beams[a] == "cavity":
            return np.eye(6)[MOSAS.index(a)][None]
        return d[a]*laser(a[::-1]) if beams[a] == "distant" else laser(_adjacent(a))
    x = {a:laser(a) for a in MOSAS}
    zero = np.zeros((1,6))
    # REF minus TMI has no laser; REF_a minus REF_adj(a), halved, has both.
    emitted = {a:x[_adjacent(a[::-1])]-x[a[::-1]] if a in RETAINED else zero for a in MOSAS}
    local = {a:-x[a] if a in RETAINED else -x[_adjacent(a)] for a in MOSAS}
    received = {a:x[a[::-1]] for a in MOSAS}
    return _tails(emitted,local,received,d,steps)


def _phases(f,d_s,steps):
    """(frequency, step): derivative, sign and delays before the noisy one."""
    before = np.array([sum(d_s[a] for a in beam[:n]) for _,_,beam,n in steps])
    sign = np.array([s for _,s,_,_ in steps])
    return -2j*np.pi*f[:,None]*sign*np.exp(-2j*np.pi*f[:,None]*before)


def _frequencies(frequencies_hz):
    f = np.asarray(frequencies_hz)
    if f.ndim != 1 or not f.size or f.dtype.kind not in "fiu" or not np.isfinite(f).all() or f.min() < 0:
        raise ValueError("nonnegative real frequency vector required")
    return f.astype(float)


def _psd(value,shape):
    y = np.asarray(value,dtype=float)
    y = y[...,None] if y.ndim == len(shape)-1 else y
    y = np.broadcast_to(y,shape)
    if not np.isfinite(y).all() or y.min() < 0:
        raise ValueError("finite nonnegative spectra required")
    return y


def _project(csd,channels):
    if channels == ("A","E","T"):
        m = xyz_to_aet_matrix()
        return m@csd@m.T
    if channels != ("X","Y","Z"):
        raise ValueError("expected XYZ or AET channels")
    return csd


def ranging_laser_csd(frequencies_hz,light_times_s,ranging_psd,laser_psd,*,nyquist_hz,nodes,
        locking=None,generation=2,channels=("A","E","T")):
    """CSD (frequency, 3, 3) of ranging noise multiplying laser noise.

    ranging_psd and laser_psd are functions of |f| giving one-sided spectra,
    in s^2/Hz per link (LINKS order) and 1/Hz per laser (MOSA order), or one
    common value. The laser spectrum must include the onboard filter. Both
    noises are independent between links, between lasers and of each other.
    The midpoint rule uses nodes points on -nyquist_hz..nyquist_hz; its step
    must resolve both spectra and the inverse of the TDI delays: about 1 mHz.
    Products that sampling folds back are left out: at most a fraction
    f/(2 nyquist_hz) of the result for white spectra.
    """
    f = _frequencies(frequencies_hz)
    d_s = _delays(light_times_s)
    if not (np.isfinite(nyquist_hz) and nyquist_hz > 0) or type(nodes) is not int or nodes < 2:
        raise ValueError("positive Nyquist frequency and at least two nodes required")
    if f.max() > nyquist_hz:
        raise ValueError("output frequency above the Nyquist frequency")
    step = 2*nyquist_hz/nodes
    g = -nyquist_hz+(np.arange(nodes)+.5)*step
    steps = _steps(generation)
    tails = _laser_tails(g,d_s,locking,steps)*np.sqrt(_psd(laser_psd(abs(g)),(nodes,6)))
    offset = f[:,None]-g
    inside = abs(offset) <= nyquist_hz
    ranging = _psd(ranging_psd(np.where(inside,abs(offset),0.)),(len(f),nodes,6))*inside[...,None]
    phase = _phases(f,d_s,steps)
    rows = np.array([s[0] for s in steps])
    links = np.array([LINKS.index(beam[n][::-1]) for _,_,beam,n in steps])
    out = np.zeros((len(f),3,3),complex)
    for link in range(6):
        p = np.flatnonzero(links == link)
        t = tails[p]
        pairs = np.einsum("pnb,qnb->npq",t,t.conj()).reshape(nodes,-1)
        # Two-sided spectra are half the one-sided ones: 2 (1/2)(1/2).
        mean = (ranging[:,:,link]@pairs).reshape(len(f),len(p),len(p))*step/2
        full = phase[:,p,None]*mean*phase[:,None,p].conj()
        for i,a in enumerate(p):
            for j,b in enumerate(p):
                out[:,rows[a],rows[b]] += full[:,i,j]
    return _project(out,tuple(channels))


def ranging_beatnote_csd(frequencies_hz,light_times_s,ranging_psd,clock_gains,*,
        generation=2,channels=("A","E","T")):
    """CSD (frequency, 3, 3) of ranging noise multiplying constant beatnotes.

    Applies when TDI combines total beatnote frequencies. It vanishes when a
    smooth trend is first removed from each beatnote. clock_gains are the
    signed SCI, REF and TMI beatnote offsets of the split-carrier calibration,
    over the nominal optical frequency. The clock correction is not included.
    """
    f = _frequencies(frequencies_hz)
    d_s = _delays(light_times_s)
    g = np.asarray(clock_gains,dtype=float)
    if g.shape != (18,) or not np.isfinite(g).all():
        raise ValueError("expected 18 finite SCI, REF and TMI gains")
    sci,ref,tmi = (dict(zip(MOSAS,v)) for v in g.reshape(3,6))
    half = {a:(ref[a]-tmi[a])/2 for a in MOSAS}
    extra = {a:(ref[a]-ref[_adjacent(a)])/2 for a in MOSAS}
    emitted = {a:half[a[::-1]]+(extra[a[::-1]] if a in RETAINED else 0.) for a in MOSAS}
    local = {a:sci[a]+half[a]-(0. if a in RETAINED else extra[a]) for a in MOSAS}
    steps = _steps(generation)
    tails = _tails(emitted,local,dict.fromkeys(MOSAS,0.),dict.fromkeys(MOSAS,1.),steps)
    noise = _psd(ranging_psd(f),(len(f),6))
    amplitude = _phases(f,d_s,steps)*tails
    per_link = np.zeros((len(f),3,6),complex)
    for k,(row,_,beam,n) in enumerate(steps):
        per_link[:,row,LINKS.index(beam[n][::-1])] += amplitude[:,k]
    out = np.einsum("fal,fl,fbl->fab",per_link,noise,per_link.conj())
    return _project(out,tuple(channels))
