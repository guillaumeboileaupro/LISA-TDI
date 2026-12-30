// SPDX-License-Identifier: GPL-3.0-only
//! Block-banded finite covariance and its strict Cholesky factor.
//! Row i of segment s stores the columns of segments s-bandwidth..=s, in
//! (bandwidth+1)*width contiguous cells; cells before segment 0 are zero.
//! Farther segment blocks are set to zero: an explicit approximation unless
//! bandwidth=segments-1. No tapering, jitter or repair of a rejected band.
use crate::{Error,retarded::{DelayTable,LinkResponse},
    spectral_secondary::{Geometry,Measure,SegmentRange,covariance_modes}};
use std::{sync::Mutex,thread};

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct Shape{pub segments:usize,pub width:usize,pub bandwidth:usize}

impl Shape{
    pub fn stride(&self)->Result<usize,Error>{
        self.bandwidth.checked_add(1).and_then(|v|v.checked_mul(self.width)).ok_or(Error::Allocation)
    }
    pub fn rows(&self)->Result<usize,Error>{self.segments.checked_mul(self.width).ok_or(Error::Allocation)}
    pub fn cells(&self)->Result<usize,Error>{
        if self.segments==0 || self.width==0 || self.bandwidth>=self.segments{return Err(Error::InvalidInput);}
        self.rows()?.checked_mul(self.stride()?).ok_or(Error::Allocation)
    }
}

fn zeros(n:usize)->Result<Vec<f64>,Error>{
    let mut v=Vec::new();v.try_reserve_exact(n).map_err(|_|Error::Allocation)?;
    v.resize(n,0.);Ok(v)
}

/// Covariance blocks within the bandwidth, from symmetric tiles of the dense
/// kernel, so that every stored cell equals the dense one bit for bit.
/// Tiles do not depend on the worker count. max_working_bytes covers the
/// output and one tile per worker; max_terms covers all tiles together.
pub fn covariance(delays:&DelayTable<'_>,response:&LinkResponse,start_s:f64,cadence_s:f64,
    generation:usize,aet:bool,geometry:&Geometry<'_>,frequencies:&[f64],measure:Measure<'_>,
    bandwidth:usize,workers:usize,max_working_bytes:usize,max_terms:usize)->Result<Vec<f64>,Error>{
    let d=geometry.dimensions().map_err(|_|Error::InvalidInput)?;
    let shape=Shape{segments:geometry.segment_count,width:3*d.rows_per_segment,bandwidth};
    let (cells,stride,q)=(shape.cells()?,shape.stride()?,shape.width);
    if workers==0 || workers>256{return Err(Error::InvalidInput);}
    // New segments per tile: each tile also repeats bandwidth earlier ones.
    let step=(2*(bandwidth+1)).min(shape.segments);
    let tiles=shape.segments.div_ceil(step);
    let workers=workers.min(tiles);
    let budget=cells.checked_mul(8).and_then(|v|max_working_bytes.checked_sub(v)).ok_or(Error::Allocation)?/workers;
    let mut out=zeros(cells)?;
    {
        let jobs=Mutex::new(out.chunks_mut(step*q*stride).enumerate());
        let work=||->Result<(),Error>{loop{
            let job=jobs.lock().map_err(|_|Error::Worker)?.next();
            let Some((tile,rows))=job else{return Ok(())};
            let new=tile*step;let first=new.saturating_sub(bandwidth);
            let count=rows.len()/(q*stride)+new-first;
            let range=SegmentRange{first,count};
            let c=covariance_modes(delays,response,start_s,cadence_s,generation,aet,geometry,
                frequencies,measure,range,range,budget,max_terms/tiles)?;
            for (i,row) in rows.chunks_exact_mut(stride).enumerate(){
                let s=new+i/q;
                let low=s.saturating_sub(bandwidth);
                let from=((new-first)*q+i)*count*q+(low-first)*q;
                let len=(s-low+1)*q;
                row[stride-len..].copy_from_slice(&c[from..from+len]);
            }
        }};
        thread::scope(|scope|{
            let handles:Vec<_>=(0..workers).map(|_|scope.spawn(&work)).collect();
            handles.into_iter().map(|h|h.join().map_err(|_|Error::Worker)?).collect::<Result<Vec<_>,_>>()
        })?;
    }
    Ok(out)
}

/// Lower factor L in the same band layout, with L L^T the banded covariance.
/// Pivots are tested on the diagonally equilibrated matrix; singular or
/// unresolved bands are rejected. O(segments bandwidth^2 width^3).
pub fn cholesky(covariance:&[f64],shape:Shape,max_working_bytes:usize,max_terms:usize)->Result<Vec<f64>,Error>{
    let (cells,w,n,q)=(shape.cells()?,shape.stride()?,shape.rows()?,shape.width);
    if covariance.len()!=cells || covariance.iter().any(|x|!x.is_finite()){return Err(Error::InvalidInput);}
    if cells.checked_add(n).and_then(|v|v.checked_mul(8)).ok_or(Error::Allocation)?>max_working_bytes{
        return Err(Error::Allocation);
    }
    if cells.checked_mul(w).ok_or(Error::Allocation)?>max_terms{return Err(Error::InvalidInput);}
    let mut scale=zeros(n)?;
    for (i,v) in scale.iter_mut().enumerate(){
        let x=covariance[i*w+w-q+i%q];
        if x<=0.{return Err(Error::NotPositive);}
        *v=x.sqrt();
    }
    let floor=64.*f64::EPSILON*w as f64;
    let mut l=zeros(cells)?;
    for i in 0..n{
        let s=i/q;
        let low=s.saturating_sub(shape.bandwidth)*q;
        // Column c of row i is at c+shift(i) in its stored row.
        let at=|row:usize,c:usize|row*w+c+shape.bandwidth*q-(row/q)*q;
        let (done,rest)=l.split_at_mut(i*w);
        for j in low..=i{
            let mut a=covariance[at(i,j)]/scale[i]/scale[j];
            if j/q==s{
                let b=covariance[at(j,i)]/scale[i]/scale[j];
                if (a-b).abs()>1e-12{return Err(Error::InvalidInput);}
                a=0.5*a+0.5*b;
            }
            let (p,len)=(at(i,low)-i*w,j-low);
            let dot=|x:&[f64],y:&[f64]|x.iter().zip(y).map(|(x,y)|x*y).sum::<f64>();
            if i==j{
                let v=a-dot(&rest[p..p+len],&rest[p..p+len]);
                if !v.is_finite() || v<=floor{return Err(Error::NotPositive);}
                rest[p+len]=v.sqrt();
            }else{
                let v=a-dot(&rest[p..p+len],&done[at(j,low)..at(j,low)+len]);
                rest[p+len]=v/done[at(j,j)];
            }
        }
    }
    for (row,s) in l.chunks_exact_mut(w).zip(&scale){for v in row{*v*=s;}}
    if l.iter().any(|v|!v.is_finite()){return Err(Error::NonFinite);}
    Ok(l)
}

/// Joint Gaussian negative log-density from a factor returned by cholesky.
pub fn gaussian_nll(data:&[f64],factor:&[f64],shape:Shape)->Result<f64,Error>{
    let (cells,w,n,q)=(shape.cells()?,shape.stride()?,shape.rows()?,shape.width);
    if data.len()!=n || factor.len()!=cells || data.iter().chain(factor).any(|x|!x.is_finite()){
        return Err(Error::InvalidInput);
    }
    let mut z=zeros(n)?;
    let (mut logdet,mut quadratic)=(0.,0.);
    for (i,row) in factor.chunks_exact(w).enumerate(){
        let low=(i/q).saturating_sub(shape.bandwidth)*q;
        let pivot=w-q+i%q;
        if row[pivot]<=0.{return Err(Error::NotPositive);}
        let known=row[pivot-(i-low)..pivot].iter().zip(&z[low..i]).map(|(a,b)|a*b).sum::<f64>();
        z[i]=(data[i]-known)/row[pivot];
        logdet+=2.*row[pivot].ln();quadratic+=z[i]*z[i];
    }
    let nll=0.5*(n as f64*std::f64::consts::TAU.ln()+logdet+quadratic);
    if nll.is_finite(){Ok(nll)}else{Err(Error::NonFinite)}
}

#[cfg(test)]
mod tests{
    use super::*;
    use crate::spectral_secondary::Window;
    use gw_rust::stationary_fourier::{Limits,real_gaussian_nll};

    const T:[f64;2]=[-100.,4000.];
    const TAU_S:[[f64;6];2]=[[8.1,8.2,8.3,8.4,8.5,8.6],[8.2,8.3,8.2,8.3,8.6,8.7]];
    const RATE:[[f64;6];2]=[[2e-5;6];2];
    fn band(bandwidth:usize,workers:usize,bytes:usize)->Result<Vec<f64>,Error>{
        let delays=DelayTable::new(&T,&TAU_S,&RATE).unwrap();
        let g=Geometry{segment_samples:32,overlap_samples:16,segment_count:9,
            window:Window::PeriodicHann,detrend_mean:true,bins:&[3,5]};
        let f:Vec<f64>=(0..200).map(|i|(i as f64+0.5)*0.125/200.).collect();
        let w=vec![1.;12*f.len()];
        covariance(&delays,&LinkResponse::secondary(),80.,4.,2,true,&g,&f,
            Measure::Independent(&w),bandwidth,workers,bytes,2_000_000_000)
    }
    // Dense symmetric matrix holding only the stored blocks.
    fn dense(b:&[f64],s:Shape)->Vec<f64>{
        let (n,w,q)=(s.rows().unwrap(),s.stride().unwrap(),s.width);
        let mut out=vec![0.;n*n];
        for i in 0..n{for c in 0..w{
            let j=((i/q)*q+c) as isize-(s.bandwidth*q) as isize;
            if j>=0{out[i*n+j as usize]=b[i*w+c];out[j as usize*n+i]=b[i*w+c];}
        }}
        out
    }

    #[test]
    fn stored_blocks_are_the_dense_ones_for_any_worker_count(){
        let full_shape=Shape{segments:9,width:12,bandwidth:8};
        let full=dense(&band(8,1,20_000_000).unwrap(),full_shape);
        for bandwidth in [0,2,3]{
            let shape=Shape{bandwidth,..full_shape};
            let one=band(bandwidth,1,20_000_000).unwrap();
            assert_eq!(one,band(bandwidth,5,20_000_000).unwrap());
            let d=dense(&one,shape);
            for i in 0..108{for j in 0..108{
                let expected=if (i/12usize).abs_diff(j/12)<=bandwidth{full[i*108+j]}else{0.};
                assert_eq!(d[i*108+j].to_bits(),expected.to_bits());
            }}
        }
        assert_eq!(band(2,1,1000),Err(Error::Allocation));
        assert_eq!(band(9,1,20_000_000),Err(Error::InvalidInput));
        assert_eq!(band(2,0,20_000_000),Err(Error::InvalidInput));
    }

    #[test]
    fn factor_reproduces_the_dense_likelihood(){
        for bandwidth in [2,8]{
            let shape=Shape{segments:9,width:12,bandwidth};
            let c=band(bandwidth,3,20_000_000).unwrap();
            let l=cholesky(&c,shape,1_000_000,10_000_000).unwrap();
            let d=dense(&c,shape);
            let x:Vec<f64>=(0..108).map(|i|(i as f64*1.7).sin()*d[i*109].sqrt()).collect();
            let reference=real_gaussian_nll(&x,&d,Limits{max_working_bytes:1_000_000,max_terms:10_000_000}).unwrap();
            assert!((gaussian_nll(&x,&l,shape).unwrap()-reference).abs()<1e-8*reference.abs().max(1.));
        }
    }

    #[test]
    fn strict_admission(){
        let s=Shape{segments:3,width:1,bandwidth:1};
        // Tridiagonal correlation 0.8 is not positive definite.
        let c=[0.,1.,0.8,1.,0.8,1.];
        assert_eq!(cholesky(&c,s,1000,1000),Err(Error::NotPositive));
        let c=[0.,4.,1.,4.,1.,4.];
        let l=cholesky(&c,s,1000,1000).unwrap();
        // det [[4,1,0],[1,4,1],[0,1,4]] = 56.
        let zero=gaussian_nll(&[0.;3],&l,s).unwrap();
        assert!((zero-0.5*(3.*std::f64::consts::TAU.ln()+56f64.ln())).abs()<1e-14);
        assert_eq!(cholesky(&c,s,8,1000),Err(Error::Allocation));
        assert_eq!(cholesky(&c,s,1000,1),Err(Error::InvalidInput));
        assert_eq!(cholesky(&c[1..],s,1000,1000),Err(Error::InvalidInput));
        assert!(gaussian_nll(&[f64::NAN;3],&l,s).is_err());
    }
}
