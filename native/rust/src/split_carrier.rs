// SPDX-License-Identifier: GPL-3.0-only
//! Retarded xi/eta composition of the split SCI/REF/TMI carrier graph.
//!
//! LISA-Noise owns the 18 local carrier measurements over 39 primitives,
//! labelled by receiver-first MOSAs. This layer owns the intermediary
//! combinations and maps MOSA ij to the sender-first directed link ji.
//! Calibration is fixed over the observation; clock noise is propagated,
//! not corrected (no sideband or ranging measurement is composed here).
use crate::{Error,retarded::{LINKS,LinkResponse,REVERSE}};
use lisa_noise_kernels::carrier::{self,Term,ADJACENT,CARRIERS,MOSAS,PRIMITIVES};

pub use lisa_noise_kernels::carrier::{DRIVER_LABELS,PRIMITIVES as DRIVERS};

const SCI:usize=0;
const REF:usize=6;
const TMI:usize=12;

// MOSAs 12, 23 and 31 carry the lasers retained in eta.
fn retained(mosa:usize)->bool{matches!(MOSAS[mosa],"12"|"23"|"31")}

/// For link ji received on MOSA ij, with D the link's differentiated delay:
///
/// xi_ij = SCI_ij + (REF_ij-TMI_ij)/2 + D (REF_ji-TMI_ji)/2.
/// eta_ij = xi_ij + D (REF_ji-REF_jk)/2 for ij in {12,23,31},
/// eta_ij = xi_ij + (REF_ik-REF_ij)/2 otherwise, k the third spacecraft.
///
/// Coefficients of one primitive at one epoch are combined before any
/// harmonic is evaluated, so the removed lasers cancel identically rather
/// than by subtraction of large retarded phases.
pub fn eta_response(gains:&[f64;CARRIERS],optical:&[f64;6])->Result<LinkResponse,Error>{
    let terms=carrier::carrier_terms(gains,optical).map_err(|e|match e{
        lisa_noise_kernels::Error::Allocation=>Error::Allocation,
        _=>Error::InvalidInput,
    })?;
    let mut local:[Vec<(usize,f64)>;6]=std::array::from_fn(|_|Vec::new());
    let mut delayed=local.clone();
    for link in 0..6{
        let (sender,receiver)=LINKS[link];
        let (here,there)=(REVERSE[link],link);
        // Both layers' label orders are checked instead of assumed.
        if MOSAS[here]!=format!("{receiver}{sender}") || MOSAS[there]!=format!("{sender}{receiver}"){
            return Err(Error::InvalidInput);
        }
        let mut sums=[[0.;PRIMITIVES];2];
        let mut add=|row:usize,scale:f64,at_emission:bool|->Result<(),Error>{
            for Term{primitive,reception,coefficient,..} in terms.iter().filter(|t|t.measurement==row){
                let epoch=match (reception,at_emission){
                    (None,false)=>0,
                    (None,true)=>1,
                    (Some(r),false) if *r==here=>1,
                    // A delayed SCI would need a second, different link.
                    _=>return Err(Error::InvalidInput),
                };
                sums[epoch][*primitive]+=scale*coefficient;
            }
            Ok(())
        };
        add(SCI+here,1.,false)?;
        add(REF+here,0.5,false)?;
        add(TMI+here,-0.5,false)?;
        add(REF+there,0.5,true)?;
        add(TMI+there,-0.5,true)?;
        let (mosa,at_emission)=if retained(here){(there,true)}else{(ADJACENT[here],false)};
        add(REF+mosa,0.5,at_emission)?;
        add(REF+ADJACENT[mosa],-0.5,at_emission)?;
        for (out,row) in [&mut local[link],&mut delayed[link]].into_iter().zip(&sums){
            out.extend(row.iter().enumerate().filter(|(_,c)|**c!=0.).map(|(a,&c)|(a,c)));
        }
    }
    let response=LinkResponse{drivers:PRIMITIVES,local,delayed};
    response.validate()?;
    Ok(response)
}

#[cfg(test)]
mod tests{
    use super::*;
    use crate::retarded::DelayTable;
    use crate::spectral_secondary::{covariance,covariance_modes,Geometry,Measure,SegmentRange,Window};

    #[test]
    fn retained_lasers_and_local_cancellation(){
        let r=eta_response(&[0.;CARRIERS],&[1.;6]).unwrap();
        // Links 21->MOSA 12 and 31->MOSA 13 of spacecraft 1.
        let laser=|v:&[(usize,f64)]|v.iter().copied().filter(|t|t.0<6).collect::<Vec<_>>();
        let i=|s:&str|MOSAS.iter().position(|m|*m==s).unwrap();
        for (link,(sender,receiver)) in LINKS.iter().enumerate(){
            let kept=|s:usize|i(["12","23","31"][s-1]);
            assert_eq!(laser(&r.local[link]),[(kept(*receiver),-1.)]);
            assert_eq!(laser(&r.delayed[link]),[(kept(*sender),1.)]);
            // TMI readout, test mass: +r v at reception and at emission.
            let tm=|v:&[(usize,f64)]|v.iter().copied().filter(|t|(6..12).contains(&t.0)).collect::<Vec<_>>();
            assert_eq!(tm(&r.local[link]),[(6+REVERSE[link],1.)]);
            assert_eq!(tm(&r.delayed[link]),[(6+link,1.)]);
        }
        assert!(eta_response(&[f64::NAN;CARRIERS],&[1.;6]).is_err());
        assert!(eta_response(&[0.;CARRIERS],&[0.;6]).is_err());
    }

    #[test]
    fn reduced_limit_matches_secondary_kernel(){
        let t=[-100.,1000.];let rate=[[1e-4,2e-4,-3e-4,-1e-4,2e-4,-2e-4];2];
        let tau0=[8.1,8.2,8.3,8.4,8.5,8.6];
        let tau=t.map(|t|std::array::from_fn(|j|tau0[j]+t*rate[0][j]));
        let delays=DelayTable::new(&t,&tau,&rate).unwrap();
        let g=Geometry{segment_samples:8,overlap_samples:4,segment_count:2,
            window:Window::PeriodicHann,detrend_mean:true,bins:&[1,3]};
        let f=[0.009,0.041,0.073];
        let reduced:[[f64;12];3]=std::array::from_fn(|n|std::array::from_fn(|a|(1+n+2*a) as f64));
        let mut full=vec![0.;3*PRIMITIVES];
        for n in 0..3{for l in 0..6{
            full[n*PRIMITIVES+18+REVERSE[l]]=reduced[n][l];
            full[n*PRIMITIVES+6+REVERSE[l]]=reduced[n][6+l];
        }}
        let r=eta_response(&[0.;CARRIERS],&[1.;6]).unwrap();
        let all=SegmentRange{first:0,count:2};
        let a=covariance(&delays,80.,4.,2,true,&g,&f,&reduced,4_000_000,40_000_000).unwrap();
        let b=covariance_modes(&delays,&r,80.,4.,2,true,&g,&f,Measure::Independent(&full),
            all,all,4_000_000,40_000_000).unwrap();
        for i in 0..24{for j in 0..24{
            assert!((a[i*24+j]-b[i*24+j]).abs()<1e-13*(a[i*25]*a[j*25]).sqrt());
        }}
        assert_eq!(covariance_modes(&delays,&r,80.,4.,2,true,&g,&f,Measure::Independent(&full),
            all,all,64,40_000_000),Err(Error::Allocation));
        assert!(covariance_modes(&delays,&r,80.,4.,2,true,&g,&f,Measure::Independent(&full[1..]),
            all,all,4_000_000,40_000_000).is_err());
    }
}
