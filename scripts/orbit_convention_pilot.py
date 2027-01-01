# SPDX-License-Identifier: GPL-3.0-only
"""Orbit frames, time scales and relativistic delays against LISA Orbits.

Four questions on official ESA CReMA 2.0 files, over one year:
1. light times, clocks and pseudoranges against LISA Orbits on its own hourly
   input, both reading the files as LISA Orbits does;
2. what the heliocentric origin of the files changes, once states are moved to
   the solar-system barycentre;
3. which time scale the positions and velocities of the files belong to;
4. what the three-day sampling changes compared with hourly states.

Directories: the three-day TCB files of the other pilots, the three-day TDB
files, the hourly CReMA files and the hourly LISA Orbits 2.0.1 files, each
with one file per spacecraft named *lisa1*, *lisa2*, *lisa3*. The Sun and
planets come from the Astropy built-in ephemeris (ERFA, a few km for the Sun).
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

from astropy import units
from astropy.coordinates import get_body_barycentric_posvel, solar_system_ephemeris
from astropy.time import Time
import erfa
import lisaconstants
from lisaorbits import OEMOrbits
import lisaorbits
import numpy as np
from scipy.interpolate import make_interp_spline
from gw_constants import C_M_S
from lisa_tdi.ephemeris import GeometricDelays, HermiteOrbit, read_esa_oem_states
from lisa_tdi.optical_links import LINKS
from lisa_tdi.native_broadband import NativeGeometry
from lisa_tdi.native_relativistic import NativeRelativisticDelays
from lisa_tdi.relativistic import (L_B, Body, ProperClock, RelativisticDelays, barycentric,
    tcb_compatible)
from moving_arm_laser_pilot import EPOCH, HASHES

DAY = 86400.
HOURLY_HASHES = (
    "0f24fb3314404b030395a2258c24628ce633b3180675e2f36581fa0d2803a16a",
    "9049e32cce61be07ca6c2097175e6ce1ef21b986a650087352861818a570ef32",
    "a5a310d82d4ab5e7426c4fb3dbe4e494290511e399b0517d8b2190ea96d3643a",
)
# The hashes LISA Orbits 3.1.0 itself pins for "esa-trailing" 2.0.1.
SIMULATOR_HASHES = (
    "e947c32023905db0e153db0b6f787e9ed6c9a2d772d715b944f27a9d8b427297",
    "550c1c64ff6e5e086d6d1d00b8b4e8c5fd9fd59a81b394f1adb3b11aa550fc31",
    "987e475dc987703af163400bc0966e0d7d240fd2c6c0b75cd340bdf3fbe2c14c",
)
TDB_HASHES = (
    "46ed3a2535e4423b88c8f25af473d8786e067d990dd7b0687245369f07d6f95c",
    "599941150659a381719a9accc4855ba2f58a2f7aed0469c7f0c7cad5494b90ae",
    "1195e470df5d86f5ef3272881448a627d2e8e4249df4c3597fc537962bbbf3bb",
)
GM_SUN = lisaconstants.SUN_SCHWARZSCHILD_RADIUS*C_M_S**2/2
# GM in m^3/s^2, JPL DE440 (Park et al. 2021), rounded: only tides matter.
PLANETS = {"venus":3.248586e14,"earth":3.986004e14,"moon":4.902800e12,"jupiter":1.267127e17,
    "saturn":3.794058e16}
SPAN_DAYS = 365
MARGIN_DAYS = 20


def files(folder):
    return [next(iter(sorted(folder.glob(f"*lisa{i}*.oem")))) for i in (1,2,3)]


def read(folder,hashes):
    """States around the studied year, in seconds from EPOCH."""
    out = []
    for path,digest in zip(files(folder),hashes,strict=True):
        states = read_esa_oem_states(path,epoch_tcb=EPOCH,expected_sha256=digest,max_bytes=32*1024*1024)
        keep = (states[0] > -MARGIN_DAYS*DAY) & (states[0] < (SPAN_DAYS+MARGIN_DAYS)*DAY)
        out.append(tuple(a[keep] for a in states))
    return out


def raw_rows(path):
    lines = path.read_text("ascii").splitlines()
    rows = [line.split() for line in lines[lines.index("META_STOP")+1:] if line.strip()]
    return [r[0] for r in rows],np.array([[float(x) for x in r[1:7]] for r in rows])


def body(name,t):
    """Barycentric orbit of a body as a table in TCB-compatible lengths."""
    epoch = Time(EPOCH,scale="tcb")+t*units.s
    p,v = get_body_barycentric_posvel(name,epoch.tdb)
    return HermiteOrbit(*tcb_compatible((t,p.xyz.to_value("m").T,v.xyz.to_value("m/s").T)))


def model(states,bodies):
    geometry = GeometricDelays(tuple(HermiteOrbit(*s) for s in states))
    clocks = [ProperClock(o,bodies,zero_s=0.,start_s=-DAY,stop_s=(SPAN_DAYS+1)*DAY)
              for o in geometry.spacecraft]
    return RelativisticDelays(geometry,tuple(bodies)),clocks


def ranges(relativistic,clocks,t):
    light = np.column_stack([relativistic.light_time(k,t) for k in LINKS])
    pseudo = np.column_stack([relativistic.pseudorange(k,t,clocks) for k in LINKS])
    return light,pseudo


def spread(x):
    """Largest absolute value and largest peak-to-peak over the year."""
    return {"max":float(abs(x).max()),"variation":float(np.ptp(x,axis=0).max())}


def planetary_tides(orbits,sun,planets,t):
    """Proper time a heliocentric model misses: planet potentials minus the
    uniform acceleration they give the Sun, which that accelerated frame hides."""
    q = np.arange(-1,SPAN_DAYS+1.01,.25)*DAY
    origin = sun.state(q)[0]
    out = []
    for orbit in orbits:
        x,rate = orbit.state(q)[0],np.zeros(len(q))
        for planet in planets:
            line = planet.orbit.state(q)[0]-origin
            far = np.linalg.norm(line,axis=1)
            rate -= planet.gm/C_M_S**2*(1/np.linalg.norm(line-x,axis=1)-1/far-np.sum(x*line,axis=1)/far**3)
        total = make_interp_spline(q,rate,5).antiderivative()
        out.append(total(t)-total(0.))
    return out


def simulator(folder,t):
    """LISA Orbits on the same files: light time, pseudorange, clocks."""
    offset = (Time(EPOCH,scale="tcb")-Time(lisaconstants.LISA_EPOCH_TCB,scale="tcb")).sec
    orbits = OEMOrbits(*map(str,files(folder)),t_init=offset)
    links = [int(k[::-1]) for k in LINKS]  # receiver first there, sender first here
    q = t+offset
    return orbits.compute_ltt(q,links),orbits.compute_ppr(q,links),orbits.compute_tps_deviation(q,[1,2,3])


def native_backend(states,at_rest,relativistic,clocks,t,reference):
    """Rust light times and pseudoranges against Python and LISA Orbits."""
    hourly = np.arange(0,SPAN_DAYS*24+1)*3600.
    started = time.perf_counter()
    light,pseudo = ranges(relativistic,clocks,hourly)
    python = time.perf_counter()-started
    delays = NativeRelativisticDelays(NativeGeometry(states),[(GM_SUN,at_rest)])
    native_clocks = delays.clocks(zero_s=0.,start_s=-DAY,stop_s=(SPAN_DAYS+1)*DAY)
    started = time.perf_counter()
    a = delays.light_times(hourly)
    b,_ = delays.pseudoranges(hourly,native_clocks)
    native = time.perf_counter()-started
    shared,_ = delays.pseudoranges(hourly,native_clocks,workers=4)
    ltt,ppr,tps = reference
    ranging,deviation = delays.pseudoranges(t,native_clocks)
    return {"times":len(hourly),"python_s":python,"native_one_worker_s":native,
        "light_time_minus_python_s":spread(a.light_time_s-light)["max"],
        "pseudorange_minus_python_s":spread(b-pseudo)["max"],
        "light_time_minus_lisa_orbits_s":spread(delays.light_times(t).light_time_s-ltt)["max"],
        "pseudorange_minus_lisa_orbits_s":spread(ranging-ppr)["max"],
        "clock_minus_lisa_orbits_s":spread(deviation-tps)["max"],
        "identical_with_four_workers":bool(np.array_equal(b,shared))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("three_day","tdb","hourly","simulator"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    solar_system_ephemeris.set("builtin")
    t = np.linspace(0,SPAN_DAYS,731)*DAY
    table = np.arange(-MARGIN_DAYS-5,SPAN_DAYS+MARGIN_DAYS+6.)*DAY
    at_rest = Body(GM_SUN,HermiteOrbit(table,np.zeros((len(table),3)),np.zeros((len(table),3))))

    # 1. Same files, same reading as LISA Orbits.
    official = read(args.simulator,SIMULATOR_HASHES)
    relativistic,clocks = model(official,[at_rest])
    light,pseudo = ranges(relativistic,clocks,t)
    ltt,ppr,tps = simulator(args.simulator,t)
    own = np.column_stack([c.deviation(t) for c in clocks])
    shapiro = np.column_stack([relativistic.shapiro(k,t) for k in LINKS])
    same = {"light_time_s":spread(light-ltt),"pseudorange_s":spread(pseudo-ppr),"clock_s":spread(own-tps),
        "shapiro_range_s":[float(shapiro.min()),float(shapiro.max())],
        "clock_minus_light_time_s":spread(pseudo-light)}

    still_sun = (table,np.zeros((len(table),3)),np.zeros((len(table),3)))
    native = native_backend(official,still_sun,relativistic,clocks,t,(ltt,ppr,tps))

    # 2. Barycentric states, and planets for the clocks.
    sun = body("sun",table)
    moved = [barycentric(tcb_compatible(s),sun) for s in official]
    still = [tcb_compatible(s) for s in official]
    full = [Body(GM_SUN,sun)]+[Body(gm,body(n,table)) for n,gm in PLANETS.items()]
    helio = model(still,[at_rest])
    light0,pseudo0 = ranges(*helio,t)
    light1,pseudo1 = ranges(*model(moved,[Body(GM_SUN,sun)]),t)
    light2,pseudo2 = ranges(*model(moved,full),t)
    tide = planetary_tides(helio[0].geometry.spacecraft,sun,full[1:],t)
    pseudo3 = pseudo0+np.column_stack([tide[int(k[1])-1]-tide[int(k[0])-1] for k in LINKS])
    x,v = sun.state(t)
    drift = x-x.mean(axis=0)
    origin = {"light_time_s":spread(light1-light0),"pseudorange_sun_only_s":spread(pseudo1-pseudo0),
        "pseudorange_with_planets_s":spread(pseudo2-pseudo0),
        "pseudorange_with_planets_and_tides_s":spread(pseudo2-pseudo3),
        "sun_distance_light_s":[float(a) for a in np.sort(np.linalg.norm(x,axis=1))[[0,-1]]/C_M_S],
        "sun_displacement_over_year_light_s":float(np.linalg.norm(x[-1]-x[0])/C_M_S),
        "sun_speed_m_s":float(np.linalg.norm(v,axis=1).max()),
        # Left after a constant arrival-time offset, worst source direction.
        "arrival_time_left_after_offset_s":float(np.linalg.norm(drift,axis=1).max()/C_M_S)}
    bias = erfa.bp00(2451545.,0.)[0]  # ICRS to mean J2000 equator and equinox
    angle = float(np.arcsin(np.linalg.norm(bias-bias.T)/(2*np.sqrt(2))))
    origin["frame_bias"] = {"rad":angle,"light_s_at_1_au":angle*lisaconstants.ASTRONOMICAL_UNIT/C_M_S}

    # 3. Time labels, and which lengths the numbers are.
    for path,digest in zip(files(args.tdb),TDB_HASHES,strict=True):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("OEM checksum mismatch")
    label,identical = 0.,True
    for a,b in zip(files(args.three_day),files(args.tdb),strict=True):
        (ta,xa),(tb,xb) = raw_rows(a),raw_rows(b)
        identical &= np.array_equal(xa,xb)
        label = max(label,float(abs((Time(ta,scale="tcb")-Time(tb,scale="tdb").tcb).sec).max()))
    slopes = []
    for time_s,position,velocity in official:
        inner = slice(10,-10)
        slope = make_interp_spline(time_s,position,5).derivative()(time_s)[inner]
        w = velocity[inner]
        slopes.append(1-np.sum(slope*w)/np.sum(w*w))
    scale = {"same_numbers_in_tcb_and_tdb_files":bool(identical),"largest_label_difference_s":label,
        "one_minus_position_slope_over_velocity":[float(s) for s in slopes],"L_B":L_B,
        "light_time_change_s":spread(light0-light)}

    # 4. Three-day against hourly states of the same trajectory.
    coarse,fine = read(args.three_day,HASHES),read(args.hourly,HOURLY_HASHES)
    sampling = {}
    nodes = coarse[0][0]
    nodes = nodes[(nodes > 0) & (nodes < SPAN_DAYS*DAY)]
    dense = [HermiteOrbit(*tcb_compatible(s)) for s in fine]
    checks = np.arange(0,SPAN_DAYS*24,5)*3600.+1800.
    for name,change in (("as read",lambda s:s),("rescaled",tcb_compatible)):
        thin = [HermiteOrbit(*change(s)) for s in coarse]
        truth = [HermiteOrbit(*change(s)) for s in fine]
        gap = [np.linalg.norm(a.state(checks)[0]-b.state(checks)[0],axis=1) for a,b in zip(thin,truth)]
        g,h = GeometricDelays(tuple(thin)),GeometricDelays(tuple(truth))
        delay,rate = (np.column_stack([np.subtract(g.at(k,checks)[j],h.at(k,checks)[j]) for k in LINKS])
                      for j in (0,1))
        sampling[name] = {"position_m":{"median":float(np.median(gap)),"max":float(np.max(gap))},
            "light_time_s":{"median":float(np.median(abs(delay))),"max":float(abs(delay).max())},
            "light_time_rate_max":float(abs(rate).max())}
    thin = [HermiteOrbit(*tcb_compatible(s)) for s in coarse]
    shared = np.array([np.linalg.norm(a.state(nodes)[0]-b.state(nodes)[0],axis=1) for a,b in zip(thin,dense)])
    sampling["at_shared_nodes_m"] = {"median":float(np.median(shared)),"max":float(shared.max())}

    report = {"model":"light time, proper clocks and pseudoranges at order 1/c^2, ESA CReMA 2.0",
        "limitations":"one year, Astropy built-in Sun, no ground-tracking or measured pseudoranges",
        "versions":{"lisaorbits":lisaorbits.__version__,"numpy":np.__version__,"erfa":erfa.__version__},
        "source_sha256":{"three_day":HASHES,"hourly":HOURLY_HASHES,"simulator":SIMULATOR_HASHES,"tdb":TDB_HASHES},
        "epoch_tcb":EPOCH,"span_days":SPAN_DAYS,"same_input_as_lisa_orbits":same,"native_backend":native,"heliocentric_origin":origin,
        "time_scale":scale,"sampling":sampling,"elapsed_s":time.perf_counter()-started}
    text = json.dumps(report)
    if args.output:
        args.output.write_text(text+"\n")
    print(text)
    if not (same["light_time_s"]["max"] < 1e-9 and same["pseudorange_s"]["max"] < 1e-9):
        raise AssertionError("delays differ from LISA Orbits")
    if not (max(native["light_time_minus_python_s"],native["pseudorange_minus_python_s"]) < 1e-12
            and max(native["light_time_minus_lisa_orbits_s"],native["pseudorange_minus_lisa_orbits_s"]) < 1e-9
            and native["identical_with_four_workers"]):
        raise AssertionError("native delays differ")
    if not origin["pseudorange_with_planets_and_tides_s"]["variation"] < origin["light_time_s"]["variation"]/50:
        raise AssertionError("pseudoranges depend on the frame")
    if not (identical and max(abs(s-L_B) for s in slopes) < 1e-12):
        raise AssertionError("time scale of the file lengths")


if __name__ == "__main__":
    main()
