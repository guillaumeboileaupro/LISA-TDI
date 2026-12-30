// SPDX-License-Identifier: GPL-3.0-only
//! Direct finite-window covariance from continuous secondary-noise modes.
//! The positive-frequency independent primitive weights are one-sided
//! integrated variances, not FFT coefficients nor PSD densities.
use crate::{Error,retarded::{DelayTable,visit_secondary_terms}};
pub use gw_rust::stationary_fourier::Geometry;
use gw_rust::stationary_fourier::{Limits,multichannel_coefficients};
use std::f64::consts::TAU;

pub use gw_rust::welch_statistics::Window;

const DRIVERS:usize=12;
const VIRTUAL:usize=2*3*DRIVERS;

#[derive(Clone,Copy)]
struct Term{index:usize,relative_s:f64,weight:f64}

fn mul(a:usize,b:usize)->Result<usize,Error>{a.checked_mul(b).ok_or(Error::Allocation)}
fn add(a:usize,b:usize)->Result<usize,Error>{a.checked_add(b).ok_or(Error::Allocation)}
fn sum(v:&[usize])->Result<usize,Error>{v.iter().try_fold(0,|a,&b|add(a,b))}
fn zeros(n:usize)->Result<Vec<f64>,Error>{
    let mut x=Vec::new();x.try_reserve_exact(n).map_err(|_|Error::Allocation)?;
    x.resize(n,0.);Ok(x)
}
fn shared_error(e:gw_rust::stationary_fourier::Error)->Error{
    use gw_rust::stationary_fourier::Error as E;
    match e{E::Budget|E::Overflow=>Error::Allocation,E::NonFinite=>Error::NonFinite,_=>Error::InvalidInput}
}

/// Exact covariance for the declared finite quadrature measure. Native
/// paths are cached once; one frequency's complex response is projected
/// through the same shared Fourier operator as the observation.
/// No temporal interpolation, stationary output approximation, or jitter.
/// Dense output is unavoidable for general moving arms; workspace is
/// independent of the number of frequency nodes (excluding caller inputs).
pub fn covariance(delays:&DelayTable<'_>,start_s:f64,cadence_s:f64,generation:usize,
    aet:bool,geometry:&Geometry<'_>,frequencies:&[f64],weights:&[[f64;DRIVERS]],
    max_working_bytes:usize,max_terms:usize)->Result<Vec<f64>,Error>{
    let d=geometry.dimensions().map_err(shared_error)?;
    let count=d.used_samples;
    if !start_s.is_finite() || !cadence_s.is_finite() || cadence_s<=0. ||
       !matches!(generation,1|2) || frequencies.is_empty() || frequencies.len()!=weights.len() ||
       !frequencies.iter().all(|&f|f.is_finite() && f>0. && f<=0.5/cadence_s) ||
       frequencies.windows(2).any(|p|p[0]>=p[1]) ||
       weights.iter().flatten().any(|&v|!v.is_finite()||v<0.) ||
       !(1..count).all(|i|{
           let t=start_s+cadence_s*i as f64;
           t.is_finite() && t>start_s+cadence_s*(i-1) as f64
       }){
        return Err(Error::InvalidInput);
    }
    let entries=mul(count,72*generation)?; // 6 beams * 4g links * 3 primitives
    let rows=mul(3,d.rows)?;
    let cells=mul(rows,rows)?;
    let harmonic=mul(count,VIRTUAL)?;
    let coeff=mul(d.rows,VIRTUAL)?;
    let basis=mul(d.rows_per_segment,geometry.segment_samples)?;
    let shared=sum(&[basis,geometry.segment_samples,coeff])?;
    // Two full matrices for compensated accumulation, one frequency
    // response, and shared projection scratch. Term storage is explicit.
    let bytes=add(mul(entries,std::mem::size_of::<Term>())?,
        mul(sum(&[mul(2,cells)?,harmonic,shared])?,8)?)?;
    if bytes>max_working_bytes{return Err(Error::Allocation);}
    let projection=sum(&[harmonic,basis,mul(coeff,geometry.segment_samples)?])?;
    let gram=mul(cells,DRIVERS*2)?;
    let per_mode=sum(&[mul(entries,4)?,mul(harmonic,4)?,projection,gram])?;
    if add(entries,mul(frequencies.len(),per_mode)?)?>max_terms{return Err(Error::InvalidInput);}
    let mut paths=Vec::new();paths.try_reserve_exact(entries).map_err(|_|Error::Allocation)?;
    visit_secondary_terms(delays,start_s,cadence_s,generation,count,|i,o,a,offset,weight|{
        let relative_s=i as f64*cadence_s-offset;
        if !relative_s.is_finite() || !weight.is_finite(){return Err(Error::NonFinite);}
        paths.push(Term{index:i*VIRTUAL+(o*DRIVERS+a)*2,relative_s,weight});Ok(())
    })?;
    if paths.len()!=entries{return Err(Error::InvalidInput);}
    let mut response=zeros(harmonic)?;
    let mut result=zeros(cells)?;
    let mut correction=zeros(cells)?;
    let q=d.rows_per_segment;
    for (&f,w) in frequencies.iter().zip(weights){
        response.fill(0.);
        for t in &paths{
            let phase=TAU*f*t.relative_s;
            if !phase.is_finite(){return Err(Error::NonFinite);}
            let (s,c)=phase.sin_cos();
            response[t.index]+=t.weight*c;
            response[t.index+1]+=t.weight*s;
        }
        // Rotate each primitive quadrature independently.
        if aet{
            let (s6,s2,s3)=(6f64.sqrt(),2f64.sqrt(),3f64.sqrt());
            for row in response.chunks_exact_mut(VIRTUAL){
                for a in 0..2*DRIVERS{
                    let (x,y,z)=(row[a],row[2*DRIVERS+a],row[4*DRIVERS+a]);
                    row[a]=(2.*x-y-z)/s6;
                    row[2*DRIVERS+a]=(z-y)/s2;
                    row[4*DRIVERS+a]=(x+y+z)/s3;
                }
            }
        }
        let projected=multichannel_coefficients(geometry,VIRTUAL,&response,
                    Limits{max_working_bytes:shared*8,max_terms:projection}).map_err(shared_error)?;
        // Projected layout is (segment, output, driver, quadrature, Fourier row).
        // Each physical row references the corresponding virtual coefficients.
        let index=|r:usize,a:usize,part:usize|{
            let seg=r/(3*q);let o=(r/q)%3;let k=r%q;
            seg*VIRTUAL*q+(2*(o*DRIVERS+a)+part)*q+k
        };
        let norm=w.map(f64::sqrt);
        for i in 0..rows{
            for j in i..rows{
                let mut v=0.;
                for a in 0..DRIVERS{
                    let scale=norm[a];
                    let (ir,ii)=(projected[index(i,a,0)]*scale,projected[index(i,a,1)]*scale);
                    let (jr,ji)=(projected[index(j,a,0)]*scale,projected[index(j,a,1)]*scale);
                    v+=ir*jr+ii*ji;
                }
                let k=i*rows+j;
                let x=v-correction[k];let next=result[k]+x;
                correction[k]=(next-result[k])-x;result[k]=next;
            }
        }
    }
    for i in 0..rows{for j in i+1..rows{result[j*rows+i]=result[i*rows+j];}}
    if !result.iter().all(|x|x.is_finite()){return Err(Error::NonFinite);}
    Ok(result)
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn zero_measure_and_budget(){
        let t=[-100.,1000.];let tau=[[8.;6];2];let rate=[[0.;6];2];
        let delays=DelayTable::new(&t,&tau,&rate).unwrap();
        let g=Geometry{segment_samples:8,overlap_samples:4,segment_count:2,
            window:Window::PeriodicHann,detrend_mean:true,bins:&[1,3]};
        let cov=covariance(&delays,80.,4.,2,true,&g,&[0.01],&[[0.;12]],2_000_000,2_000_000).unwrap();
        assert_eq!(cov.len(),24*24);assert!(cov.iter().all(|&v|v==0.));
        assert!(covariance(&delays,80.,4.,2,true,&g,&[0.01],&[[1.;12]],32,2_000_000).is_err());
        assert!(covariance(&delays,80.,4.,2,true,&g,&[0.13],&[[1.;12]],2_000_000,2_000_000).is_err());
    }
}
