# SPDX-License-Identifier: GPL-3.0-only
"""Independent DDPC link and PyTDI-1/2 comparison on shared retarded geometry."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import resource
import time

import numpy as np
from gw_constants import C_M_S, LISA_NOMINAL_ARM_M
from lisagwresponse import ResponseFromStrain
from pytdi import michelson

from lisa_tdi.channel_basis import xyz_to_aet_matrix
from lisa_tdi.optical_links import LINKS
from lisa_tdi.plane_wave import PolarizationFrame, link_response, xyz_response
from directional_response_pilot import model_from_directory
from moving_arm_laser_pilot import HASHES, EPOCH


class Harmonic(ResponseFromStrain):
    def compute_hplus(self,t):
        return np.real(self.amplitudes[0]*np.exp(2j*np.pi*self.frequency*t))

    def compute_hcross(self,t):
        return np.real(self.amplitudes[1]*np.exp(2j*np.pi*self.frequency*t))


def metrics(actual, reference):
    # Use vector norms per channel over the valid time/polarization axes.
    norm=np.linalg.norm(reference,axis=(0,2))
    error=np.linalg.norm(actual-reference,axis=(0,2))
    cross=np.sum(actual*reference.conj(),axis=(0,2))
    return dict(relative_rms=(error/norm).tolist(),
                relative_to_max_channel=(error/max(norm)).tolist(),
                phase_rad=np.angle(cross).tolist(),
                norm_relative_to_max=(norm/max(norm)).tolist())


def run(directory):
    start=time.perf_counter()
    model=model_from_directory(directory)
    t=np.arange(2048)*.5
    interior=slice(300,-300)
    # External convention: receiver-first labels. Same Cartesian vectors
    # and coordinate-time epoch; intentionally no EME2000->ICRS or SSB transform.
    ddpc=np.array([int(link[::-1]) for link in LINKS])
    pos=[{i+1:(lambda q,i=i,j=j:model.spacecraft[i].state(q)[0][...,j])
          for i in range(3)} for j in range(3)]
    ltt={int(link[::-1]):(lambda q,link=link:model.at(link,q)[0]) for link in LINKS}
    delay={}
    rate={}
    for link in LINKS:
        key=f"d_{link[::-1]}"
        delay[key],rate[key]=model.at(link,t)
    combos={g:[c.build(delay,2.,delay_derivatives=rate,order=7) for c in cs]
            for g,cs in ((1,(michelson.X1_ETA,michelson.Y1_ETA,michelson.Z1_ETA)),
                         (2,(michelson.X2_ETA,michelson.Y2_ETA,michelson.Z2_ETA)))}
    basis=xyz_to_aet_matrix()
    records=[]
    for ra,dec in ((.8,.4),(2.3,-.6)):
        external=Harmonic(ra,dec,x=pos[0],y=pos[1],z=pos[2],ltt=ltt,
                          shift_sun="never",orbits="unused")
        frame=PolarizationFrame(external.u,external.v,external.k)
        for f in (.0001,.0003,.001,.003,.01,.03,.06,.1,
                  C_M_S/(4*LISA_NOMINAL_ARM_M), C_M_S/(2*LISA_NOMINAL_ARM_M),
                  3*C_M_S/(4*LISA_NOMINAL_ARM_M)):
            external.frequency=f
            links=np.zeros((len(t),6,2),complex)
            xyz={g:np.zeros((len(t),3,2),complex) for g in combos}
            for p in (0,1):
                for amp,part in ((1.,1.),(-1j,1j)):
                    external.amplitudes=np.zeros(2,complex)
                    external.amplitudes[p]=amp
                    y=external.compute_gw_response(t,ddpc)
                    links[:,:,p]+=part*y
                    measurements={f"eta_{link[::-1]}":y[:,j] for j,link in enumerate(LINKS)}
                    for g,cs in combos.items():
                        xyz[g][:,:,p]+=part*np.column_stack(
                            [c(measurements,order=15,unit="frequency") for c in cs])
            own=link_response(t,f,geometry=model,frame=frame)
            a=metrics(own[interior],links[interior])
            assert max(a["relative_rms"])<1e-9
            for g in combos:
                reference=xyz_response(t[interior],f,geometry=model,frame=frame,generation=g)
                b=metrics(np.einsum("ab,tbp->tap",basis,reference),
                           np.einsum("ab,tbp->tap",basis,xyz[g][interior]))
                assert max(b["relative_to_max_channel"])<1e-6
                assert max(abs(p) for p in b["phase_rad"])<1e-5
                records.append(dict(ra_rad=ra,dec_rad=dec,frequency_hz=f,generation=g,link=a,aet=b))
    return dict(versions={p:version(p) for p in ("lisagwresponse","pytdi","numpy")},
                source_sha256=list(HASHES),epoch_tcb=EPOCH,samples=len(t),
                interior_samples=len(t[interior]),cadence_s=.5,records=records,
                runtime_s=time.perf_counter()-start,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_directory",type=Path)
    print(json.dumps(run(parser.parse_args().orbit_directory),indent=2))
