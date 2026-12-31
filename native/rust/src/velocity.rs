// SPDX-License-Identifier: GPL-3.0-only
//! First-order spacecraft-velocity corrections to the one-way GW response.
//!
//! Terms of van der Steen et al., arXiv:2509.10038v3, Eq. (39), regrouped so
//! that every part stays finite for a wave along the link. Delay-rate
//! Jacobians of the TDI chain are applied outside this link correction.
use crate::{dot,Error,C_M_S};
use crate::broadband::{links_of,xyz_of,Frame,ResponseRow,SampledStrain};
use crate::orbit::{Constellation,LightCone,Vector};
use crate::retarded::LINKS;

/// Boost, differential, line of sight, spacecraft motion.
pub type Parts=[bool;4];

fn one_link(geometry:&Constellation,strain:&SampledStrain,frame:Frame,parts:Parts,
        link:usize,t:f64,cone:LightCone)->Result<Option<f64>,Error>{
    let (s,r)=LINKS[link];
    let (u,v,k)=frame.vectors();
    let n=cone.direction;
    let receiver=geometry.state(r-1,t)?.1.map(|x|x/C_M_S);
    let emitter=geometry.state(s-1,t-cone.tau_s)?.1.map(|x|x/C_M_S);
    let relative:Vector=std::array::from_fn(|i|receiver[i]-emitter[i]);
    let nk:Vector=std::array::from_fn(|i|n[i]-k[i]);
    // 1-k.n without cancellation.
    let closing=dot(nk,nk)/2.;
    let delta=cone.tau_s*closing;
    let right=t-dot(cone.receiver_m,k)/C_M_S;
    let (Some(slope),Some(mean),Some(at_receiver),Some(at_emitter))=(
        strain.mean_derivative(right,delta)?,strain.mean(right,delta)?,
        strain.mean(right,0.)?,strain.mean((right-delta).max(strain.start()),0.)?) else{return Ok(None);};
    let (nu,nv)=(dot(n,u),dot(n,v));
    let quadratic=|h:[f64;2]|(nu*nu-nv*nv)*h[0]+2.*nu*nv*h[1];
    // a.h.n for a transverse-traceless h.
    let bilinear=|a:Vector,h:[f64;2]|{
        let (au,av)=(dot(a,u),dot(a,v));
        h[0]*(au*nu-av*nv)+h[1]*(au*nv+av*nu)
    };
    let across:Vector=std::array::from_fn(|i|relative[i]-dot(relative,n)*n[i]);
    let ratio=|x:f64|if closing>0.{x/closing}else{0.};
    let terms=[
        -(dot(n,emitter)-dot(k,receiver))*cone.tau_s/2.*quadratic(slope),
        -ratio(dot(relative,nk))/2.*quadratic(at_emitter),
        -bilinear(across,mean)-ratio(dot(across,k))/2.*quadratic(mean),
        bilinear(receiver,at_receiver)-bilinear(emitter,at_emitter),
    ];
    let y=terms.iter().zip(parts).filter(|(_,keep)|*keep).map(|(x,_)|x).sum::<f64>();
    if !y.is_finite(){return Err(Error::NonFinite);}
    Ok(Some(y))
}

/// Correction of the six links, to be added to `broadband::link_response`.
pub fn link_correction(geometry:&Constellation,strain:&SampledStrain,frame:Frame,
        times:&[f64],parts:Parts,workers:usize)->Result<Vec<ResponseRow<6>>,Error>{
    links_of(geometry,times,workers,|link,t,cone|one_link(geometry,strain,frame,parts,link,t,cone))
}

/// Correction of XYZ, to be added to `broadband::xyz_response`.
pub fn xyz_correction(geometry:&Constellation,strain:&SampledStrain,frame:Frame,times:&[f64],
        parts:Parts,generation:usize,workers:usize)->Result<Vec<ResponseRow<3>>,Error>{
    xyz_of(geometry,times,generation,workers,|link,t,cone|one_link(geometry,strain,frame,parts,link,t,cone))
}

#[cfg(test)]
mod tests{
    use super::*;
    use crate::orbit::Orbit;

    fn constellation(speed:Vector)->Constellation{
        let t=vec![-300.,-100.,100.,300.];
        let d=2.5e9;
        Constellation::new([[0.,0.,0.],[d,0.,0.],[0.,d,0.]].map(|p:Vector|Orbit::new(t.clone(),
            t.iter().map(|&x|std::array::from_fn(|i|p[i]+speed[i]*x)).collect(),vec![speed;4]).unwrap()))
    }

    #[test]
    fn common_velocity_is_a_lorentz_boost(){
        // All spacecraft move at the same velocity along the wave: in the
        // common rest frame the wave is static-arm with Doppler-shifted
        // frequency, so its response amplitude and phase are known.
        let beta=1e-5;
        let f=0.01;
        let w=std::f64::consts::TAU*f;
        let grid=(0..4001).map(|i|-200.+0.1*i as f64).collect::<Vec<_>>();
        let h=grid.iter().map(|&x|[(w*x).cos(),0.]).collect::<Vec<_>>();
        let m=grid.iter().map(|&x|[-w*(w*x).sin(),0.]).collect::<Vec<_>>();
        let strain=SampledStrain::new(&h,-200.,0.1,Some(&m)).unwrap();
        let frame=Frame::new([1.,0.,0.],[0.,1.,0.],[0.,0.,1.]).unwrap();
        let moving=constellation([0.,0.,beta*C_M_S]);
        let tau=2.5e9/C_M_S;
        let shifted=w*(1.-beta);
        for t in [-20.,0.,13.]{
            let y=crate::broadband::link_response(&moving,&strain,frame,&[t],1).unwrap()[0].values[0]
                +link_correction(&moving,&strain,frame,&[t],[true;4],1).unwrap()[0].values[0];
            // Links across the wave: y=-[h(t)-h(t-tau)]/2 at the shifted frequency.
            let expected=-((shifted*t).cos()-(shifted*(t-tau)).cos())/2.;
            assert!((y-expected).abs()<2e-9,"{y} {expected}");
        }
    }

    #[test]
    fn finite_along_the_wave(){
        let h=(0..401).map(|i|[(0.1*i as f64).sin(),(0.1*i as f64).cos()]).collect::<Vec<_>>();
        let strain=SampledStrain::new(&h,-200.,1.,None).unwrap();
        let frame=Frame::new([0.,1.,0.],[0.,0.,1.],[1.,0.,0.]).unwrap();
        let rows=link_correction(&constellation([3e4,1e4,0.]),&strain,frame,&[0.],[true;4],1).unwrap();
        assert!(rows[0].values.iter().all(|x|x.is_finite()));
    }
}
