# SPDX-License-Identifier: GPL-3.0-only
"""Split one sampled TDI computation between independent batch tasks.

  example RUN           write a small synthetic input in RUN
  prepare RUN ...       write RUN/plan.json: inputs, parameters and rows of each task
  task RUN INDEX        compute one part; does nothing if it is already complete
  merge RUN             check every part and write RUN/xyz.f64

Tasks share only the RUN directory. A killed task leaves no partial result, so
it can simply be submitted again. Links are little-endian doubles in six
columns, 12, 21, 13, 31, 23 and 32 (sender first). Delays are an .npz file
with times_s, light_times_s and light_time_rates.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from lisa_tdi.michelson import Measurement
from lisa_tdi.native_retarded import michelson_xyz_native
from lisa_tdi.retarded import TabulatedDelays


def digest(path):
    h = hashlib.sha256()
    with open(path,"rb") as stream:
        while data := stream.read(2**20):
            h.update(data)
    return h.hexdigest()


def write(path,save):
    """Write under a temporary name, then rename: a file is complete or absent."""
    temporary = path.with_name(f".{path.name}.{os.uname().nodename}.{os.getpid()}")
    try:
        with open(temporary,"wb") as stream:
            save(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path,value):
    write(path,lambda s: s.write((json.dumps(value,indent=2)+"\n").encode()))


def example(run,samples):
    """White noise on slowly moving arms: a resource test, not a simulation."""
    run.mkdir(parents=True,exist_ok=True)
    rng = np.random.default_rng(65)
    t = np.arange(-200.,samples*.25+101,100.)
    w,phase = 2*np.pi/3.15e7,np.arange(6)
    write(run/"links.f64",lambda s: rng.normal(size=(samples,6)).astype("<f8").tofile(s))
    write(run/"delays.npz",lambda s: np.savez(s,times_s=t,
        light_times_s=8.3+.02*phase+.05*np.sin(w*t[:,None]+phase),
        light_time_rates=.05*w*np.cos(w*t[:,None]+phase)))


def prepare(run,a):
    links,delays = Path(a.links).resolve(),Path(a.delays).resolve()
    size = links.stat().st_size
    if not size or size%48:
        raise SystemExit("links must be doubles in six columns")
    samples = size//48
    if not 1<=a.tasks<=samples:
        raise SystemExit("between one task and one task per sample required")
    (run/"parts").mkdir(parents=True,exist_ok=True)
    plan = dict(links=str(links),links_sha256=digest(links),delays=str(delays),delays_sha256=digest(delays),
                samples=samples,start_s=a.start_s,cadence_s=a.cadence_s,generation=a.generation,degree=a.degree,
                observable=a.observable,edges=[samples*i//a.tasks for i in range(a.tasks+1)])
    path = run/"plan.json"
    if path.exists() and json.loads(path.read_text())!=plan:
        raise SystemExit(f"{path} describes another computation: use a new directory")
    write_json(path,plan)
    print(f"{a.tasks} tasks, {samples} samples")


def complete(run,plan_id,index):
    """Record of a part that exists, belongs to this plan and is intact."""
    data,record = (run/"parts"/f"{index:05d}.{x}" for x in ("f64","json"))
    if not data.exists() or not record.exists():
        return None
    r = json.loads(record.read_text())
    return r if r["plan_sha256"]==plan_id and r["sha256"]==digest(data) else None


def task(run,index,workers):
    plan,plan_id = json.loads((run/"plan.json").read_text()),digest(run/"plan.json")
    if not 0<=index<len(plan["edges"])-1:
        raise SystemExit("no such task")
    if complete(run,plan_id,index):
        print(f"part {index} already complete")
        return
    # The links were hashed once by prepare; each task checks only their size.
    if Path(plan["links"]).stat().st_size!=48*plan["samples"] or digest(plan["delays"])!=plan["delays_sha256"]:
        raise SystemExit("input changed since prepare")
    with np.load(plan["delays"]) as d:
        delays = TabulatedDelays(d["times_s"],d["light_times_s"],d["light_time_rates"])
    first,stop = plan["edges"][index:index+2]
    links = np.memmap(plan["links"],dtype="<f8",mode="r",shape=(plan["samples"],6))
    xyz = michelson_xyz_native(links,start_s=plan["start_s"],cadence_s=plan["cadence_s"],delays=delays,
                               generation=plan["generation"],observable=Measurement[plan["observable"]],
                               degree=plan["degree"],workers=workers,rows=(first,stop)).xyz
    data = run/"parts"/f"{index:05d}.f64"
    write(data,lambda s: xyz.astype("<f8").tofile(s))
    write_json(data.with_suffix(".json"),dict(plan_sha256=plan_id,rows=[first,stop],sha256=digest(data)))
    print(f"part {index}: rows {first} to {stop}")


def merge(run):
    plan,plan_id = json.loads((run/"plan.json").read_text()),digest(run/"plan.json")
    count = len(plan["edges"])-1
    missing = [i for i in range(count) if not complete(run,plan_id,i)]
    if missing:
        raise SystemExit("incomplete parts, submit again: "+",".join(map(str,missing)))
    if digest(plan["links"])!=plan["links_sha256"]:
        raise SystemExit("links changed since prepare")

    def save(stream):
        for i in range(count):
            stream.write((run/"parts"/f"{i:05d}.f64").read_bytes())
    write(run/"xyz.f64",save)
    if (run/"xyz.f64").stat().st_size!=24*plan["samples"]:
        raise SystemExit("unexpected output size")
    print(f"{run/'xyz.f64'}: {plan['samples']} samples of X, Y and Z, NaN where not valid")


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command",required=True)
    p = {name:commands.add_parser(name) for name in ("example","prepare","task","merge")}
    for x in p.values():
        x.add_argument("run",type=Path)
    p["example"].add_argument("--samples",type=int,default=262144)
    p["prepare"].add_argument("--links",required=True)
    p["prepare"].add_argument("--delays",required=True)
    p["prepare"].add_argument("--tasks",type=int,required=True)
    p["prepare"].add_argument("--start-s",type=float,default=0.)
    p["prepare"].add_argument("--cadence-s",type=float,required=True)
    p["prepare"].add_argument("--generation",type=int,choices=(1,2),default=2)
    p["prepare"].add_argument("--degree",type=int,default=15)
    p["prepare"].add_argument("--observable",choices=[m.name for m in Measurement],default="FRACTIONAL_FREQUENCY")
    p["task"].add_argument("index",type=int)
    p["task"].add_argument("--workers",type=int,default=1)
    a = parser.parse_args(arguments)
    if a.command=="example":
        example(a.run,a.samples)
    elif a.command=="prepare":
        prepare(a.run,a)
    elif a.command=="task":
        task(a.run,a.index,a.workers)
    else:
        merge(a.run)


if __name__=="__main__":
    sys.exit(main())
