# SPDX-License-Identifier: GPL-3.0-only
"""Bandwidth needed by the full carrier model for up to one day of data.

With arms frozen at one epoch the 57-primitive noise is stationary, so the
covariance of two segments depends only on their separation. One row of blocks
then gives the whole matrix, and the NLL error of a banded likelihood follows
from block-banded factors and block-Toeplitz products, without the day-long
moving-arm covariance. The error is measured with random probe vectors.

The transfer below is written from the measurement equations, separately from
the native kernel, and compared with it on a short record. Frozen arms also
mean constant beatnotes. The moving-arm results of full_model_band_pilot.py
are the reference for records up to 2.3 h. Levels are the illustrative ones of
that pilot, extended to 0 Hz.
"""
import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
from lisa_tdi.channel_basis import xyz_to_aet_matrix
from lisa_tdi.michelson import michelson_paths, path_links
from lisa_tdi.native_broadband import NativeGeometry
from lisa_tdi.optical_links import LINKS
from lisa_tdi.retarded import TabulatedDelays
from lisa_tdi.spectral_secondary import SPLIT_SIDEBAND_CHANNELS as P
from block_band_pilot import OVERLAP, RATE, SAMPLES, Noise, dense_covariance, observation
from finite_secondary_covariance_pilot import DAYS
from full_model_band_pilot import LOW, calibration, smooth_weights, weights
from moving_arm_laser_pilot import EPOCH, HASHES
from split_carrier_pilot import MOSAS, THIRD

STEP = SAMPLES-OVERLAP
NODES_PER_SEGMENT = 512
WIDTHS = (2,4,6,8,12,16,24,32)
DAY = int(86400*RATE)//STEP-1
LENGTHS = (8,16,32,84,168,DAY)
PROBES = 64
RETAINED = ("12","23","31")
RESULTS = Path(__file__).resolve().parents[1]/"docs/results/full-model-band-crema.json"


def static_transfer(f,tau,cal):
    """(frequency, AET, primitive) of clock-corrected TDI-2, static arms.

    Lasers cancel exactly on static arms and are left out of the budget.
    """
    ratio,m = dict(zip(MOSAS,cal.optical_ratios)),dict(zip(MOSAS,cal.modulation_ratios))
    kinds = ("sci","ref","tmi","sci_sb","ref_sb")
    gain = dict(zip([f"{k}_{a}" for k in kinds for a in MOSAS],cal.clock_gains))
    d = {a:np.exp(-2j*np.pi*f*tau[LINKS.index(a[::-1])])[:,None] for a in MOSAS}
    adjacent = {a:f"{a[0]}{THIRD(int(a[0]),int(a[1]))}" for a in MOSAS}
    unit = np.eye(len(P))
    x = lambda name:unit[P.index(name)][None]

    def beam(a,sideband):
        y = x(f"laser_{a}")
        return y+m[a]*(x(f"clock_{a[0]}")+x(f"modulation_{a}")) if sideband else y
    beat = {}
    for kind in kinds:
        for a in MOSAS:
            sb = kind.endswith("sb")
            other = d[a]*beam(a[::-1],sb) if kind.startswith("sci") else beam(adjacent[a],sb)+x(f"backlink_{a}")
            y = other-beam(a,sb)+x(f"oms_{kind}_{a}")-gain[f"{kind}_{a}"]*x(f"clock_{a[0]}")
            beat[kind,a] = y-2*ratio[a]*x(f"tm_{a}") if kind=="tmi" else y
    eta,difference,receiver,sender = {},{},{},{}
    for a in MOSAS:
        b = a[::-1]
        y = beat["sci",a]+(beat["ref",a]-beat["tmi",a])/2+d[a]*(beat["ref",b]-beat["tmi",b])/2
        extra = lambda c:(beat["ref",c]-beat["ref",adjacent[c]])/2
        eta[a] = y+(d[a]*extra(b) if a in RETAINED else -extra(a))
        reference = lambda c:beat["ref_sb",c]-beat["ref",c]
        y = beat["sci_sb",a]-beat["sci",a]
        if b not in RETAINED:
            y = y-d[a]*reference(adjacent[b])
        if a not in RETAINED:
            y = y+reference(adjacent[a])
        difference[a] = y/m[b]
        g = lambda kind,c:gain[f"{kind}_{c}"]
        half = lambda c:(g("ref",c)-g("ref",adjacent[c]))/2
        receiver[a] = -g("sci",a)-(g("ref",a)-g("tmi",a))/2+(0 if a in RETAINED else half(a))
        sender[a] = -(g("ref",b)-g("tmi",b))/2-(half(b) if a in RETAINED else 0)
    out = np.zeros((len(f),3,len(P)),complex)
    for row in range(3):
        for sign,path in zip((1,-1),michelson_paths(row+1,2)):
            mosas = [link[::-1] for link in path_links(path)]
            delay = np.ones((len(f),1),complex)
            for n,a in enumerate(mosas):
                left = sum(sender[b]+(receiver[b] if k else 0) for k,b in enumerate(mosas[n:]))
                out[:,row] += sign*delay*(eta[a]-left*difference[a])
                delay = delay*d[a]
    return np.einsum("ab,fbp->fap",xyz_to_aet_matrix(),out)


def window_rows(f):
    """Fourier coordinates of exp(2 pi i f t): (bin, part, frequency)."""
    n = np.arange(SAMPLES)
    w = .5-.5*np.cos(2*np.pi*n/SAMPLES)
    w /= np.linalg.norm(w)
    out = np.zeros((len(LOW),2,len(f)),complex)
    # Mean removal acts before the window, as in the observation contract.
    def geometric(x):
        return np.exp(1j*np.pi*x*(SAMPLES-1))*SAMPLES*np.sinc(SAMPLES*x)/np.sinc(x)
    x = f/RATE
    mean = geometric(x)/SAMPLES
    scale = w[SAMPLES//2]
    hann = lambda y:scale*(geometric(y)/2-(geometric(y+1/SAMPLES)+geometric(y-1/SAMPLES))/4)
    for i,k in enumerate(LOW):
        shift = k/SAMPLES
        plus,minus = (hann(x+s)-mean*hann(np.full_like(x,s)) for s in (-shift,shift))
        out[i,0] = (plus+minus)/2
        out[i,1] = (plus-minus)/2j
    return out


def row_blocks(tau,cal,segments,levels=weights):
    """Covariance of segment 0 with segment d, in observation row order."""
    nodes = NODES_PER_SEGMENT*segments
    df = RATE/2/nodes
    # C_d = Re sum_f b b^H exp(-2 pi i f d T): frequencies 1/T apart share
    # their phases, so they are summed first and one FFT gives every d.
    period = 2*nodes//STEP
    folded = np.zeros((period,30,30),complex)
    for start in range(0,nodes,period):
        f = (start+np.arange(period)+.5)*df
        w = levels(f,df)
        w[:,:6] = 0.
        h = static_transfer(f,tau,cal)*np.sqrt(w)[:,None]
        s = np.einsum("fap,fbp->fab",h,h.conj(),optimize=True)
        d = np.sqrt(np.einsum("faa->fa",s).real)
        # A 3 x 3 factor per frequency replaces the 57 primitives.
        low = np.linalg.cholesky(s/d[:,:,None]/d[:,None])*d[:,:,None]
        b = np.einsum("kpf,fam->fakpm",window_rows(f),low).reshape(period,30,3)
        folded += b@b.conj().swapaxes(1,2)
    half = np.exp(-1j*np.pi*np.arange(segments)/period)
    return (np.fft.fft(folded,axis=0)[:segments]*half[:,None,None]).real


def factor(blocks,segments,width):
    """Block-banded Cholesky factor, or None if not positive definite."""
    rows = []
    for s in range(segments):
        row = {}
        for t in range(max(0,s-width),s+1):
            a = blocks[s-t].T-sum((row[u]@(rows[t] if t<s else row)[u].T
                                  for u in range(max(0,s-width),t)),np.zeros((30,30)))
            if t<s:
                row[t] = np.linalg.solve(rows[t][t],a.T).T
            else:
                try:
                    row[t] = np.linalg.cholesky(a)
                except np.linalg.LinAlgError:
                    return None
        rows.append(row)
    return rows


def solve(rows,x,transpose=False):
    x = x.copy()
    for s in (reversed(range(len(rows))) if transpose else range(len(rows))):
        row = rows[s]
        if transpose:
            x[s] = np.linalg.solve(row[s].T,x[s])
            for u in row:
                if u<s:
                    x[u] -= row[u].T@x[s]
        else:
            for u in row:
                if u<s:
                    x[s] -= row[u]@x[u]
            x[s] = np.linalg.solve(row[s],x[s])
    return x


def toeplitz(blocks,x):
    """Product with the symmetric block-Toeplitz matrix of these blocks."""
    n = len(x)
    full = np.zeros((2*n,30,30))
    full[:n] = blocks[:n].transpose(0,2,1)
    full[n+1:] = blocks[1:n][::-1]
    y = np.fft.irfft(np.fft.rfft(full,axis=0)@np.fft.rfft(x,2*n,axis=0),2*n,axis=0)
    return y[:n]


def nll_error(blocks,segments,width,rng):
    """Standard deviation of the NLL error over data from the exact model."""
    rows = factor(blocks,segments,width)
    if rows is None:
        return dict(rejected=True)
    missing = blocks.copy()
    missing[:width+1] = 0.
    z = rng.standard_normal((segments,30,PROBES))
    y = solve(rows,toeplitz(missing[:segments],solve(rows,z,True)))
    square = np.sum(y*y,axis=(0,1))
    value = np.sqrt(.5*square.mean())
    # Relative uncertainty of the probe estimate of the mean square, halved.
    return dict(std_nll_difference=float(value),
        relative_uncertainty=float(square.std(ddof=1)/square.mean()/np.sqrt(PROBES)/2))


def normalized(blocks):
    sd = np.sqrt(np.diag(blocks[0]))
    return blocks/sd[:,None]/sd


def run(directory,workers):
    started = time.perf_counter()
    paths = [directory/f"trajectory_out_mida-20deg_cw_sg-2nmss_may_launch_lisa{j+1}.oem" for j in range(3)]
    native = NativeGeometry.from_esa_oem(paths,epoch_tcb=EPOCH,expected_sha256=HASHES)
    epochs = {}
    for day in DAYS:
        tau = native.tabulate(np.array([day*86400.,day*86400.+1])).light_times_s[0]
        tab = TabulatedDelays(np.array([-200.,90000.]),np.tile(tau,(2,1)),np.zeros((2,6)))
        cal = calibration(tab,1000.)
        blocks = normalized(row_blocks(tau,cal,DAY))
        entry = dict(max_correlation={str(d):float(abs(blocks[d]).max()) for d in (1,2,3,4,8,16,32,64,128,256)})
        lengths = LENGTHS if day==DAYS[0] else (DAY,)
        entry["segments"] = {str(n):{str(w):nll_error(blocks,n,w,np.random.default_rng(1))
                             for w in WIDTHS if w<n} for n in lengths}
        if day==DAYS[0]:
            count = 4
            dense = dense_covariance(observation(LOW,count),tab,NODES_PER_SEGMENT*count,workers,0.,Noise(P,weights,cal))
            mine = row_blocks(tau,cal,count)
            sd = np.sqrt(np.diag(mine[0]))
            entry["native_max_scaled_error"] = float(max(np.max(abs(
                dense[30*i:30*i+30,30*j:30*j+30]-(mine[j-i] if j>=i else mine[i-j].T))/sd[:,None]/sd)
                for i in range(count) for j in range(count)))
            smooth = normalized(row_blocks(tau,cal,DAY,smooth_weights))
            entry["smooth_modulation_control"] = {str(w):nll_error(smooth,DAY,w,np.random.default_rng(1)) for w in WIDTHS}
        epochs[str(day)] = entry
    recorded = json.loads(RESULTS.read_text())
    moving = {8:recorded["epochs"][0]["low"],16:recorded["growth"][0],32:recorded["long_record"]}
    comparison = {str(n):{w:dict(moving=v["std_nll_difference"],
            frozen=epochs["0"]["segments"][str(n)][w]["std_nll_difference"])
        for w,v in r["bandwidth"].items() if w in ("2","4","6","8") and "std_nll_difference" in v
        and w in epochs["0"]["segments"][str(n)] and "rejected" not in epochs["0"]["segments"][str(n)][w]}
        for n,r in moving.items()}
    return dict(model="57-primitive clock-corrected split carriers, TDI-2 AET, frozen ESA CReMA arms",
        sampling=dict(rate_hz=RATE,segment_samples=SAMPLES,overlap_samples=OVERLAP),low_bins=list(LOW),
        day_segments=DAY,day_coordinates=30*DAY,epochs=epochs,against_moving_arms=comparison,
        elapsed_s=time.perf_counter()-started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def check(result):
    assert result["epochs"]["0"]["native_max_scaled_error"] < 1e-12
    for epoch in result["epochs"].values():
        day = epoch["segments"][str(DAY)]
        assert "rejected" in day["2"] and day["8"]["std_nll_difference"] < 1e-2
    for widths in result["against_moving_arms"].values():
        assert widths
        for v in widths.values():
            assert abs(v["frozen"]/v["moving"]-1) < .5


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    a = parser.parse_args()
    result = run(a.orbit_directory,a.workers)
    print(json.dumps(result,indent=2,allow_nan=False))
    check(result)
