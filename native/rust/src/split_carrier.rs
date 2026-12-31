// SPDX-License-Identifier: GPL-3.0-only
//! Retarded xi/eta composition of the split SCI/REF/TMI carrier graph.
//!
//! LISA-Noise owns the 18 local carrier measurements over 39 primitives,
//! labelled by receiver-first MOSAs. This layer owns the intermediary
//! combinations and maps MOSA ij to the sender-first directed link ji.
//! Calibration is fixed, or drifts linearly with `drifting_response`.
//! `eta_response` propagates
//! clock noise uncorrected; `clock_corrected_response` removes it with the
//! SCI and REF sidebands. The processing knows the true delays unless
//! `with_ranging_error` gives it biased ones. Lasers run freely unless
//! `with_locking` ties them to other beams. `with_filter` filters every
//! measurement on board.
use crate::{Error,retarded::{Drift,Filter,LINKS,LinkResponse,LockStep,Locking,REVERSE,Ranging,Telescope}};
use lisa_noise_kernels::{carrier::{self,Term,ADJACENT,CARRIERS,MOSAS,PRIMITIVES},sideband};

pub use lisa_noise_kernels::carrier::{DRIVER_LABELS,PRIMITIVES as DRIVERS};

const SCI:usize=0;
const REF:usize=6;
const TMI:usize=12;
const CLOCK:usize=36;

pub fn sideband_driver_labels()->Vec<&'static str>{sideband::driver_labels()}
type Terms=[Vec<(usize,f64)>;6];

// MOSAs 12, 23 and 31 carry the lasers retained in eta.
fn retained(mosa:usize)->bool{matches!(MOSAS[mosa],"12"|"23"|"31")}

fn noise_error(e:lisa_noise_kernels::Error)->Error{
    match e{lisa_noise_kernels::Error::Allocation=>Error::Allocation,_=>Error::InvalidInput}
}

/// Combine whole measurement rows into local and same-link delayed terms.
/// rows(here, there) lists (measurement, scale, evaluated at emission) for
/// the receiving MOSA `here` and the emitting MOSA `there`. Coefficients of
/// one primitive at one epoch are summed before any harmonic is evaluated,
/// so exact measurement cancellations never become phase subtractions.
fn combine(terms:&[Term],drivers:usize,rows:impl Fn(usize,usize)->Vec<(usize,f64,bool)>)
    ->Result<(Terms,Terms),Error>{
    let [local,delayed,_]=combine_epochs(terms,drivers,1,rows)?;
    Ok((local,delayed))
}

/// As combine, with light received from the link in epoch `received`: 1 when
/// it shares the delay applied by the processing, 2 to keep it separate.
fn combine_epochs(terms:&[Term],drivers:usize,received:usize,
    rows:impl Fn(usize,usize)->Vec<(usize,f64,bool)>)->Result<[Terms;3],Error>{
    let mut epochs:[Terms;3]=std::array::from_fn(|_|std::array::from_fn(|_|Vec::new()));
    for link in 0..6{
        let (sender,receiver)=LINKS[link];
        let (here,there)=(REVERSE[link],link);
        // Both layers' label orders are checked instead of assumed.
        if MOSAS[here]!=format!("{receiver}{sender}") || MOSAS[there]!=format!("{sender}{receiver}"){
            return Err(Error::InvalidInput);
        }
        let mut sums=[vec![0.;drivers],vec![0.;drivers],vec![0.;drivers]];
        for (row,scale,at_emission) in rows(here,there){
            for t in terms.iter().filter(|t|t.measurement==row){
                let epoch=match (t.reception,at_emission){
                    (None,false)=>0,
                    (None,true)=>1,
                    (Some(r),false) if r==here=>received,
                    // A delayed SCI would need a second, different link.
                    _=>return Err(Error::InvalidInput),
                };
                sums[epoch][t.primitive]+=scale*t.coefficient;
            }
        }
        for (out,row) in epochs.iter_mut().zip(&sums){
            out[link].extend(row.iter().enumerate().filter(|(_,c)|**c!=0.).map(|(a,&c)|(a,c)));
        }
    }
    Ok(epochs)
}

/// For link ji received on MOSA ij, with D the link's differentiated delay:
///
/// xi_ij = SCI_ij + (REF_ij-TMI_ij)/2 + D (REF_ji-TMI_ji)/2.
/// eta_ij = xi_ij + D (REF_ji-REF_jk)/2 for ij in {12,23,31},
/// eta_ij = xi_ij + (REF_ik-REF_ij)/2 otherwise, k the third spacecraft.
fn eta_rows(here:usize,there:usize)->Vec<(usize,f64,bool)>{
    let (mosa,at_emission)=if retained(here){(there,true)}else{(ADJACENT[here],false)};
    vec![(SCI+here,1.,false),(REF+here,0.5,false),(TMI+here,-0.5,false),
         (REF+there,0.5,true),(TMI+there,-0.5,true),
         (REF+mosa,0.5,at_emission),(REF+ADJACENT[mosa],-0.5,at_emission)]
}

pub fn eta_response(gains:&[f64;CARRIERS],optical:&[f64;6])->Result<LinkResponse,Error>{
    let terms=carrier::carrier_terms(gains,optical).map_err(noise_error)?;
    let (local,delayed)=combine(&terms,PRIMITIVES,eta_rows)?;
    let response=LinkResponse{drivers:PRIMITIVES,local,delayed,telescope:None,drift:None,ranging:None,locking:None,filter:None};
    response.validate()?;
    Ok(response)
}

/// Rows of the differential clock measurement r_ij.
fn difference_rows(here:usize,there:usize,modulation:&[f64;6])->Vec<(usize,f64,bool)>{
    let (sci_sb,ref_sb)=(sideband::SCI_SB,sideband::REF_SB);
    let c=1./modulation[there];
    let mut rows=vec![(sci_sb+here,c,false),(SCI+here,-c,false)];
    for (mosa,sign,at_emission) in [(there,-1.,true),(here,1.,false)]{
        if !retained(mosa){
            let l=ADJACENT[mosa];
            rows.extend([(ref_sb+l,sign*c,at_emission),(REF+l,-sign*c,at_emission)]);
        }
    }
    rows
}

/// Clock coefficient of each link measurement at its receiver and sender.
fn couplings(local:&Terms,delayed:&Terms)->[(f64,f64);6]{
    let clock=|v:&[(usize,f64)],spacecraft:usize|v.iter()
        .find(|t|t.0==CLOCK+spacecraft-1).map_or(0.,|t|t.1);
    std::array::from_fn(|l|{
        let (sender,receiver)=LINKS[l];
        (clock(&local[l],receiver),clock(&delayed[l],sender))
    })
}

/// Eta with clock noise removed along every TDI path. With m the modulation
/// ratio and R_i = REF_SB_il - REF_il on the retained MOSA il of spacecraft
/// i, the differential clock measurement on link ji is
///
/// r_ij = (SCI_SB_ij - SCI_ij - [ji not retained] D R_j + [ij not retained] R_i)/m_ji.
///
/// It equals D q_j - q_i up to sideband readout, the modulation noise of the
/// retained MOSAs, and the mismatch between the declared sideband gains and
/// m_ji - m_ij (Doppler and clock rate offsets). REF sidebands remove the
/// noisier modulation of the other three MOSAs.
pub fn clock_corrected_response(gains:&[f64;sideband::MEASUREMENTS],optical:&[f64;6],
    modulation:&[f64;6])->Result<LinkResponse,Error>{
    let terms=sideband::terms(gains,optical,modulation).map_err(noise_error)?;
    let (local,delayed)=combine(&terms,sideband::PRIMITIVES,eta_rows)?;
    let (r_local,r_delayed)=combine(&terms,sideband::PRIMITIVES,|h,t|difference_rows(h,t,modulation))?;
    let coupling=couplings(&local,&delayed);
    let response=LinkResponse{drivers:sideband::PRIMITIVES,local,delayed,
        telescope:Some(Box::new(Telescope{coupling,local:r_local,delayed:r_delayed})),drift:None,ranging:None,locking:None,filter:None};
    response.validate()?;
    Ok(response)
}

/// Clock correction with gains(t) = gains + rates (t - reference_s). Only
/// beatnote readout gains drift; optical and modulation ratios stay fixed.
/// tracked: the correction weights follow the drifting beatnotes, otherwise
/// they keep their reference value while the instrument drifts.
pub fn drifting_response(gains:&[f64;sideband::MEASUREMENTS],optical:&[f64;6],
    modulation:&[f64;6],rates:&[f64;sideband::MEASUREMENTS],reference_s:f64,tracked:bool)
    ->Result<LinkResponse,Error>{
    let mut response=clock_corrected_response(gains,optical,modulation)?;
    // The graph is affine in the gains: only the local clock readout of each
    // measurement varies. Building it directly keeps tiny rates exact.
    let terms:Vec<Term>=rates.iter().enumerate().map(|(row,&rate)|Term{
        measurement:row,
        primitive:CLOCK+(MOSAS[row%6].as_bytes()[0]-b'1') as usize,
        reception:None,coefficient:-rate}).collect();
    let (local,delayed)=combine(&terms,sideband::PRIMITIVES,eta_rows)?;
    let (r_local,r_delayed)=combine(&terms,sideband::PRIMITIVES,|h,t|difference_rows(h,t,modulation))?;
    let coupling=if tracked{couplings(&local,&delayed)}else{[(0.,0.);6]};
    response.drift=Some(Box::new(Drift{reference_s,local,delayed,
        telescope:Telescope{coupling,local:r_local,delayed:r_delayed}}));
    response.validate()?;
    Ok(response)
}

/// Give the processing measured delays, true + bias + rate (t - reference_s)
/// per directed link, instead of the true ones. The received light keeps the
/// true delay in SCI and its sideband; every delay applied afterwards, in xi,
/// eta, TDI and the clock correction, uses the measured one. The response
/// must come from the same calibration; modulation is None without sidebands.
pub fn with_ranging_error(mut response:LinkResponse,gains:&[f64],optical:&[f64;6],
    modulation:Option<&[f64;6]>,bias_s:&[f64;6],rate:&[f64;6],reference_s:f64)->Result<LinkResponse,Error>{
    let bad=|_|Error::InvalidInput;
    let terms=match modulation{
        None=>carrier::carrier_terms(gains.try_into().map_err(bad)?,optical),
        Some(m)=>sideband::terms(gains.try_into().map_err(bad)?,optical,m),
    }.map_err(noise_error)?;
    if response.telescope.is_some()!=modulation.is_some(){return Err(Error::InvalidInput);}
    let [_,delayed,received]=combine_epochs(&terms,response.drivers,2,eta_rows)?;
    response.delayed=delayed;
    let mut received_difference:Terms=std::array::from_fn(|_|Vec::new());
    if let (Some(t),Some(m))=(&mut response.telescope,modulation){
        [_,t.delayed,received_difference]=combine_epochs(&terms,response.drivers,2,|h,s|difference_rows(h,s,m))?;
    }
    response.ranging=Some(Box::new(Ranging{reference_s,bias_s:*bias_s,rate:*rate,received,received_difference}));
    response.validate()?;
    Ok(response)
}

/// Reference beam of one laser.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Lock{Cavity,Distant,Adjacent}

/// Lock lasers, in MOSA order, on the beam seen by SCI (distant) or REF
/// (adjacent). A perfect loop cancels all in-band fluctuations of that
/// beatnote, so the laser follows from the measurement row itself: source
/// beam, readout, backlink in REF, and the clock times the beatnote. rates are
/// the gain drifts of the response, if any, with their reference time.
pub fn with_locking(mut response:LinkResponse,gains:&[f64],optical:&[f64;6],
    locks:&[Lock;6],drift:Option<(&[f64],f64)>)->Result<LinkResponse,Error>{
    let carriers=gains.get(..CARRIERS).and_then(|g|g.try_into().ok()).ok_or(Error::InvalidInput)?;
    if response.drift.is_some()!=drift.is_some() || drift.is_some_and(|d|d.0.len()!=gains.len()){
        return Err(Error::InvalidInput);
    }
    let terms=carrier::carrier_terms(carriers,optical).map_err(noise_error)?;
    let mut steps:[Option<LockStep>;6]=std::array::from_fn(|_|None);
    for (mosa,(lock,step)) in locks.iter().zip(&mut steps).enumerate(){
        let row=match lock{Lock::Cavity=>continue,Lock::Distant=>SCI,Lock::Adjacent=>REF}+mosa;
        let mut out=LockStep{source:usize::MAX,link:None,local:Vec::new(),drift:Vec::new()};
        for t in terms.iter().filter(|t|t.measurement==row){
            if t.primitive>=6{
                if t.coefficient!=0.{out.local.push((t.primitive,t.coefficient));}
            }else if t.primitive!=mosa{
                if t.coefficient!=1. || out.source!=usize::MAX{return Err(Error::InvalidInput);}
                out.source=t.primitive;
                // Light from link ji reaches MOSA ij.
                out.link=t.reception.map(|here|REVERSE[here]);
            }else if t.coefficient!=-1.{return Err(Error::InvalidInput);}
        }
        if let Some((rates,_))=drift{
            if rates[row]!=0.{out.drift.push((CLOCK+(MOSAS[mosa].as_bytes()[0]-b'1') as usize,-rates[row]));}
        }
        *step=Some(out);
    }
    response.locking=Some(Box::new(Locking{steps,reference_s:drift.map_or(0.,|d|d.1)}));
    response.validate()?;
    Ok(response)
}

/// Apply one linear filter to all measurements before they reach xi. The
/// response needs its received light separated by `with_ranging_error`, with
/// zero errors for exact ranging. Drifting beatnotes are refused. shift_hz
/// selects the onboard noise that sampling folds into the band, 0 for none.
pub fn with_filter(mut response:LinkResponse,taps:&[f64],lags_s:&[f64],shift_hz:f64)->Result<LinkResponse,Error>{
    response.filter=Some(Box::new(Filter{taps:taps.to_vec(),lags_s:lags_s.to_vec(),shift_hz}));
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

    #[test]
    fn differential_clock_measurement(){
        let m=[2.4e-1,2.401e-1,2.401e-1,2.4e-1,2.4e-1,2.401e-1];
        let mut g=[0.;sideband::MEASUREMENTS];
        for i in 0..6{
            g[i]=0.01*(i as f64-2.);g[6+i]=0.02*(i as f64-3.);g[12+i]=g[6+i];
            g[18+i]=g[i]+m[REVERSE[i]]-m[i];
            g[24+i]=g[6+i]+m[ADJACENT[i]]-m[i];
        }
        let r=clock_corrected_response(&g,&[1.;6],&m).unwrap();
        let t=r.telescope.unwrap();
        for (l,&(sender,receiver)) in LINKS.iter().enumerate(){
            let q=|v:&[(usize,f64)]|v.iter().copied().filter(|x|(36..39).contains(&x.0) && x.1.abs()>1e-13).collect::<Vec<_>>();
            let (a,b)=(q(&t.local[l]),q(&t.delayed[l]));
            assert!(a.len()==1 && a[0].0==35+receiver && (a[0].1+1.).abs()<1e-13);
            assert!(b.len()==1 && b[0].0==35+sender && (b[0].1-1.).abs()<1e-13);
            // No laser, backlink cancels, and only retained modulation remains.
            for &(p,_) in t.local[l].iter().chain(&t.delayed[l]){
                assert!(p>=18);
                if (39..45).contains(&p){assert!(retained(p-39));}
            }
        }
        assert!(clock_corrected_response(&g,&[1.;6],&[0.;6]).is_err());
    }

    #[test]
    fn linear_beatnote_drift(){
        let m=[2.4e-1,2.401e-1,2.401e-1,2.4e-1,2.4e-1,2.401e-1];
        let mut g=[0.;sideband::MEASUREMENTS];let mut v=[0.;sideband::MEASUREMENTS];
        for i in 0..6{
            g[i]=0.01*(i as f64-2.);v[i]=1e-6*(i as f64-1.5);
            g[18+i]=g[i]+m[REVERSE[i]]-m[i];g[24+i]=m[ADJACENT[i]]-m[i];
            v[18+i]=v[i];
        }
        let t=[-1000.,2000.];
        let delays=DelayTable::new(&t,&[[8.1,8.2,8.3,8.4,8.5,8.6];2],&[[0.;6];2]).unwrap();
        let geometry=Geometry{segment_samples:8,overlap_samples:4,segment_count:2,
            window:Window::PeriodicHann,detrend_mean:true,bins:&[1,3]};
        let f=[0.009,0.041,0.073];
        let mut clock=vec![0.;3*sideband::PRIMITIVES];
        for n in 0..3{for q in CLOCK..CLOCK+3{clock[n*sideband::PRIMITIVES+q]=1.;}}
        let all=SegmentRange{first:0,count:2};
        let run=|r:&LinkResponse|covariance_modes(&delays,r,80.,4.,2,true,&geometry,&f,
            Measure::Independent(&clock),all,all,4_000_000,40_000_000).unwrap();
        let largest=|c:&[f64]|(0..24).map(|i|c[i*25]).fold(0.,f64::max);
        let raw={let mut r=clock_corrected_response(&g,&[1.;6],&m).unwrap();r.telescope=None;largest(&run(&r))};
        // Static arms: linear drift cancels in TDI-2 only if it is tracked.
        let tracked=largest(&run(&drifting_response(&g,&[1.;6],&m,&v,-900.,true).unwrap()));
        let frozen=largest(&run(&drifting_response(&g,&[1.;6],&m,&v,-900.,false).unwrap()));
        assert!(tracked<1e-24*raw,"{tracked:e} {raw:e}");
        assert!(frozen>1e-12*raw,"{frozen:e} {raw:e}");
        // Zero rates reproduce constant beatnotes.
        let a=run(&clock_corrected_response(&g,&[1.;6],&m).unwrap());
        let b=run(&drifting_response(&g,&[1.;6],&m,&[0.;sideband::MEASUREMENTS],0.,true).unwrap());
        assert_eq!(a,b);
        v[0]=f64::NAN;
        assert!(drifting_response(&g,&[1.;6],&m,&v,0.,true).is_err());
        assert!(drifting_response(&g,&[1.;6],&m,&[0.;sideband::MEASUREMENTS],f64::NAN,true).is_err());
    }

    #[test]
    fn ranging_error_leaves_laser_noise_linearly(){
        let t=[-1000.,2000.];
        let delays=DelayTable::new(&t,&[[8.1,8.2,8.3,8.4,8.5,8.6];2],&[[0.;6];2]).unwrap();
        let geometry=Geometry{segment_samples:8,overlap_samples:4,segment_count:2,
            window:Window::PeriodicHann,detrend_mean:true,bins:&[1,3]};
        let f=[0.009,0.041,0.073];let all=SegmentRange{first:0,count:2};
        let weights=|laser:bool|{let mut w=vec![0.;3*PRIMITIVES];
            for n in 0..3{for a in 0..PRIMITIVES{if (a<6)==laser{w[n*PRIMITIVES+a]=1.;}}}w};
        let run=|r:&LinkResponse,w:&[f64]|covariance_modes(&delays,r,80.,4.,2,true,&geometry,&f,
            Measure::Independent(w),all,all,4_000_000,40_000_000).unwrap();
        let largest=|c:&[f64]|(0..24).map(|i|c[i*25]).fold(0.,f64::max);
        let (gains,optical)=([0.1;CARRIERS],[1.;6]);
        let base=eta_response(&gains,&optical).unwrap();
        let biased=|e:f64,rate:f64|with_ranging_error(base.clone(),&gains,&optical,None,
            &[e,-2.*e,0.5*e,e,-e,3.*e],&[rate;6],-900.).unwrap();
        let laser=weights(true);
        let exact=largest(&run(&base,&laser));
        let (small,large)=(largest(&run(&biased(1e-6,0.),&laser)),largest(&run(&biased(1e-5,0.),&laser)));
        assert!(small>1e6*exact,"{small:e} {exact:e}");
        assert!((large/small-100.).abs()<1e-2,"{}",large/small);
        // No error: same covariance as the model without ranging.
        let other=weights(false);
        let (a,b)=(run(&base,&other),run(&biased(0.,0.),&other));
        for i in 0..24{for j in 0..24{assert!((a[i*24+j]-b[i*24+j]).abs()<1e-13*(a[i*25]*a[j*25]).sqrt());}}
        // Delays must stay positive and the calibration must match.
        assert!(covariance_modes(&delays,&biased(-9.,0.),80.,4.,2,true,&geometry,&f,
            Measure::Independent(&other),all,all,4_000_000,40_000_000).is_err());
        assert!(with_ranging_error(base.clone(),&gains[1..],&optical,None,&[0.;6],&[0.;6],0.).is_err());
        assert!(with_ranging_error(base.clone(),&gains,&optical,Some(&[0.2;6]),&[0.;6],&[0.;6],0.).is_err());
        assert!(with_ranging_error(base,&gains,&optical,None,&[f64::NAN;6],&[0.;6],0.).is_err());
    }

    #[test]
    fn locked_lasers_follow_their_beatnote(){
        use Lock::{Adjacent as A,Cavity as C,Distant as D};
        let t=[-1000.,2000.];
        let delays=DelayTable::new(&t,&[[8.1,8.2,8.3,8.4,8.5,8.6];2],&[[0.;6];2]).unwrap();
        let geometry=Geometry{segment_samples:8,overlap_samples:4,segment_count:2,
            window:Window::PeriodicHann,detrend_mean:true,bins:&[1,3]};
        let f=[0.009,0.041,0.073];let all=SegmentRange{first:0,count:2};
        let gains:[f64;CARRIERS]=std::array::from_fn(|i|0.01*(i as f64-7.));let optical=[1.;6];
        let base=eta_response(&gains,&optical).unwrap();
        // MOSAs 12,21,13,31,23,32: N1-12 style chain.
        let locked=with_locking(base.clone(),&gains,&optical,&[C,D,A,D,A,A],None).unwrap();
        let step=locked.locking.as_ref().unwrap().steps[1].clone().unwrap();
        assert_eq!((step.source,step.link),(0,Some(0)));
        assert_eq!(step.local,[(19,1.),(37,-gains[1])]);
        let step=locked.locking.as_ref().unwrap().steps[2].clone().unwrap();
        assert_eq!((step.source,step.link),(0,None));
        assert_eq!(step.local,[(14,1.),(26,1.),(36,-gains[8])]);
        // TDI-2 with static arms and exact delays cancels every laser, so
        // locking changes nothing, noise fed through the loops included.
        let run=|r:&LinkResponse|covariance_modes(&delays,r,80.,4.,2,true,&geometry,&f,
            Measure::Independent(&[1.;3*PRIMITIVES]),all,all,8_000_000,80_000_000).unwrap();
        let (a,b)=(run(&base),run(&locked));
        for i in 0..24{for j in 0..24{assert!((a[i*24+j]-b[i*24+j]).abs()<1e-12*(a[i*25]*a[j*25]).sqrt());}}
        // Loops without a free laser, and mismatched calibrations.
        assert!(with_locking(base.clone(),&gains,&optical,&[D,D,A,D,A,A],None).is_err());
        assert!(with_locking(base.clone(),&gains[1..],&optical,&[C;6],None).is_err());
        assert!(with_locking(base,&gains,&optical,&[C;6],Some((&[0.;CARRIERS],0.))).is_err());
    }

    #[test]
    fn filter_sees_doppler_shifted_light(){
        let t=[-1000.,2000.];
        let rate=[[1e-6,2e-6,-3e-6,-1e-6,2e-6,-2e-6];2];
        let tau=t.map(|t|std::array::from_fn(|j|[8.1,8.2,8.3,8.4,8.5,8.6][j]+t*rate[0][j]));
        let delays=DelayTable::new(&t,&tau,&rate).unwrap();
        let geometry=Geometry{segment_samples:8,overlap_samples:4,segment_count:2,
            window:Window::PeriodicHann,detrend_mean:true,bins:&[1,3]};
        let f=[0.009,0.041,0.073];let all=SegmentRange{first:0,count:2};
        let (gains,optical)=([0.1;CARRIERS],[1.;6]);
        let base=eta_response(&gains,&optical).unwrap();
        let exact=with_ranging_error(base.clone(),&gains,&optical,None,&[0.;6],&[0.;6],0.).unwrap();
        let laser:Vec<f64>=(0..3*PRIMITIVES).map(|k|if k%PRIMITIVES<6{1.}else{0.}).collect();
        let run=|r:&LinkResponse|covariance_modes(&delays,r,80.,4.,2,true,&geometry,&f,
            Measure::Independent(&laser),all,all,8_000_000,80_000_000).unwrap();
        let largest=|c:&[f64]|(0..24).map(|i|c[i*25]).fold(0.,f64::max);
        let filtered=|taps:&[f64],lags:&[f64]|run(&with_filter(exact.clone(),taps,lags,0.).unwrap());
        // Unit tap: no filter.
        let plain=run(&exact);
        let unit=filtered(&[1.],&[0.]);
        // The residual is tiny, so rounding is relative to the unit lasers.
        for (a,b) in plain.iter().zip(&unit){assert!((a-b).abs()<1e-14*largest(&plain).sqrt());}
        // A pure lag leaves laser noise as arm rate times lag would.
        let (one,ten)=(largest(&filtered(&[1.],&[1.])),largest(&filtered(&[1.],&[10.])));
        assert!(one>1e3*largest(&plain) && (ten/one-100.).abs()<1.,"{one:e} {ten:e} {:e}",largest(&plain));
        assert!(with_filter(base,&[1.],&[0.],0.).is_err());
        assert!(with_filter(exact.clone(),&[1.,2.],&[0.],0.).is_err());
        assert!(with_filter(exact.clone(),&[],&[],0.).is_err());
        // Folded laser noise does not cancel at all, unlike the plain residual.
        let folded=run(&with_filter(exact.clone(),&[1.],&[0.],4.).unwrap());
        assert!(largest(&folded)>1e-2,"{:e}",largest(&folded));
        assert!(with_filter(exact.clone(),&[1.],&[0.],f64::NAN).is_err());
        assert!(with_filter(exact,&[f64::NAN],&[0.],0.).is_err());
    }
}
