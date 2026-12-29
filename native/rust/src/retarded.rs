// SPDX-License-Identifier: GPL-3.0-only
//! Sampled phase/frequency TDI on a supplied directed light-time table.
use crate::Error;
use std::thread;

pub const LINKS: [(usize,usize); 6] = [(1,2),(2,1),(1,3),(3,1),(2,3),(3,2)];

pub struct DelayTable<'a> {
    times: &'a [f64],
    delays: &'a [[f64;6]],
    rates: &'a [[f64;6]],
}

impl<'a> DelayTable<'a> {
    pub fn new(times: &'a [f64], delays: &'a [[f64;6]], rates: &'a [[f64;6]])
        -> Result<Self,Error> {
        if times.len()<2 || times.len()!=delays.len() || times.len()!=rates.len()
            || !times.iter().all(|v|v.is_finite())
            || !times.windows(2).all(|p|p[1]>p[0] && (p[1]-p[0]).is_finite())
            || !delays.iter().flatten().all(|v|v.is_finite() && *v>0.)
            || !rates.iter().flatten().all(|v|v.is_finite() && *v<1.) {
            return Err(Error::InvalidInput);
        }
        Ok(Self{times,delays,rates})
    }
    pub fn at(&self, link: usize, time: f64) -> Result<(f64,f64),Error> {
        if link>=6 || !time.is_finite() || time<self.times[0]
            || time>self.times[self.times.len()-1] { return Err(Error::InvalidInput); }
        let i=(self.times.partition_point(|v|*v<=time)-1).min(self.times.len()-2);
        let h=self.times[i+1]-self.times[i];
        let u=(time-self.times[i])/h;
        let a=self.delays[i][link];
        let delta=self.delays[i+1][link]-a;
        let va=self.rates[i][link];
        let vb=self.rates[i+1][link];
        let c2=3.*delta-h*(2.*va+vb);
        let c3=-2.*delta+h*(va+vb);
        let tau=a+u*(h*va+u*(c2+u*c3));
        let rate=va+u*(2.*c2+3.*u*c3)/h;
        if !tau.is_finite() || tau<=0. || !rate.is_finite() || rate>=1. {
            return Err(Error::InvalidInput);
        }
        Ok((tau,rate))
    }
    pub fn chain(&self,time:f64,links:&[usize])->Result<(f64,f64),Error>{
        if !time.is_finite(){return Err(Error::InvalidInput);}
        let (mut offset,mut jac)=(0.,1.);
        for &link in links {
            let (tau,rate)=self.at(link,time-offset)?;
            offset+=tau;
            jac*=1.-rate;
            if !offset.is_finite() || !jac.is_finite(){return Err(Error::NonFinite);}
        }
        Ok((offset,jac))
    }
}

pub(crate) fn paths(generation:usize)->Result<[[[usize;8];2];3],Error>{
    if generation!=1 && generation!=2{return Err(Error::InvalidInput);}
    let mut out=[[[0;8];2];3];
    for center in 1..=3 {
        let next=center%3+1;
        let prev=(center+1)%3+1;
        for (beam,arms) in [[prev,next,next,prev],[next,prev,prev,next]].iter().enumerate(){
            for (i,&arm) in arms.iter().take(2*generation).enumerate(){
                out[center-1][beam][2*i]=LINKS.iter().position(|&p|p==(arm,center)).ok_or(Error::InvalidInput)?;
                out[center-1][beam][2*i+1]=LINKS.iter().position(|&p|p==(center,arm)).ok_or(Error::InvalidInput)?;
            }
        }
    }
    Ok(out)
}

fn weights(degree:usize)->Result<[f64;32],Error>{
    if !(3..=31).contains(&degree) || degree%2==0{return Err(Error::InvalidInput);}
    let mut w=[0.;32];
    w[0]=1.;
    for k in 1..=degree {w[k]=-w[k-1]*(degree+1-k) as f64/k as f64;}
    Ok(w)
}

// Exact grid points need no stencil. Off-grid queries require full support.
// Shift all barycentric terms by the nearest-pole distance: it cancels in
// the quotient and prevents overflow at a query very close to a grid point.
fn sample(x:&[[f64;6]],link:usize,q:f64,degree:usize,w:&[f64;32])->Option<f64>{
    if !q.is_finite() || q<0. || q>(x.len()-1) as f64 {return None;}
    let center=q.floor() as usize;
    let u=q-center as f64;
    if u==0. {return Some(x[center][link]);}
    let start=center.checked_sub(degree/2)?;
    if start+degree>=x.len(){return None;}
    let scale=u.min(1.-u);
    let (mut numerator,mut denominator)=(0.,0.);
    for (k,&weight) in w.iter().take(degree+1).enumerate(){
        let term=weight*(scale/(u-(k as f64-(degree/2) as f64)));
        numerator+=term*x[start+k][link];
        denominator+=term;
    }
    Some(numerator/denominator)
}

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Observable { Phase, FractionalFrequency }
#[derive(Clone,Copy,Debug)]
pub struct Row {
    pub xyz: [f64;3],
    pub valid: [bool;3],
}
#[derive(Clone,Copy,Debug)]
pub struct SampleGrid {
    pub start_s:f64,
    pub cadence_s:f64,
    pub generation:usize,
    pub observable:Observable,
    pub degree:usize,
    pub workers:usize,
}

/// Evaluate each original link once per final retarded sample. No padding or
/// periodic wrap. Sample-parallel workers write disjoint ordered chunks.
pub fn michelson_xyz(x:&[[f64;6]], delays:&DelayTable<'_>, grid:SampleGrid)
    ->Result<Vec<Row>,Error>{
    let w=weights(grid.degree)?;
    let paths=paths(grid.generation)?;
    if x.len()<=grid.degree || !x.iter().flatten().all(|v|v.is_finite())
        || !grid.start_s.is_finite() || !grid.cadence_s.is_finite() || grid.cadence_s<=0.
        || grid.workers==0 || grid.workers>256 {return Err(Error::InvalidInput);}
    let time=|i:usize|grid.start_s+grid.cadence_s*i as f64;
    if !(1..x.len()).all(|i|time(i).is_finite() && time(i)>time(i-1)){
        return Err(Error::InvalidInput);
    }
    let row=|i:usize|->Result<Row,Error>{
        let t=time(i);
        let mut out=Row{xyz:[0.;3],valid:[true;3]};
        for (channel,beams) in paths.iter().enumerate(){
            for (b,beam) in beams.iter().enumerate(){
                let sign=if b==0 {1.}else{-1.};
                let (mut offset,mut jac)=(0.,1.);
                let len=4*grid.generation;
                for (k,&link) in beam.iter().take(len).enumerate(){
                    if let Some(value)=sample(x,link,i as f64-offset/grid.cadence_s,grid.degree,&w){
                        let weighted=if grid.observable==Observable::FractionalFrequency {jac*value}else{value};
                        out.xyz[channel]+=sign*weighted;
                    }else{out.valid[channel]=false;}
                    // Even invalid samples must have consistent ephemeris support.
                    if k+1<len{
                        let (tau,rate)=delays.at(link,t-offset)?;
                        offset+=tau;
                        jac*=1.-rate;
                        if !offset.is_finite() || !jac.is_finite(){return Err(Error::NonFinite);}
                    }
                }
            }
            if !out.valid[channel]{out.xyz[channel]=f64::NAN;}
            else if !out.xyz[channel].is_finite(){return Err(Error::NonFinite);}
        }
        Ok(out)
    };
    let chunk=x.len().div_ceil(grid.workers.min(x.len()));
    thread::scope(|scope|{
        let jobs=(0..x.len()).step_by(chunk).map(|start|{
            let row=&row;
            scope.spawn(move || (start..(start+chunk).min(x.len())).map(row).collect::<Result<Vec<_>,_>>())
        }).collect::<Vec<_>>();
        let mut out=Vec::new();
        out.try_reserve_exact(x.len()).map_err(|_|Error::Allocation)?;
        for job in jobs {out.extend(job.join().map_err(|_|Error::Worker)??);}
        Ok(out)
    })
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn affine_chain_and_support(){
        let times=[-100.,1000.];
        let slopes=[0.0001,0.0002,-0.0003,-0.0001,0.,0.0002];
        let a=[8.,8.1,8.4,8.3,8.2,8.5];
        let vals=times.map(|t|std::array::from_fn(|j|a[j]+t*slopes[j]));
        let rates=[slopes;2];
        let table=DelayTable::new(&times,&vals,&rates).unwrap();
        let (d,j)=table.chain(50.,&[0,2]).unwrap();
        assert!(((50.-d)-((1.-slopes[2])*((1.-slopes[0])*50.-a[0])-a[2])).abs()<2e-14);
        assert!((j-(1.-slopes[0])*(1.-slopes[2])).abs()<1e-15);
        assert!(table.at(0,-101.).is_err());
    }
    #[test]
    fn cubic_stencil(){
        let x=(0..32).map(|i|[(i as f64).powi(3);6]).collect::<Vec<_>>();
        let w=weights(7).unwrap();
        assert!(sample(&x,0,0.5,7,&w).is_none());
        assert_eq!(sample(&x,0,31.,7,&w),Some(31_f64.powi(3)));
        assert!((sample(&x,0,12.875,7,&w).unwrap()/12.875_f64.powi(3)-1.).abs()<1e-14);
    }
    #[test]
    fn tdi2_paths_and_parallel_order(){
        let p=paths(2).unwrap();
        assert_eq!(p[0][0],[3,2,1,0,1,0,3,2]);
        assert_eq!(p[0][1],[1,0,3,2,3,2,1,0]);
        let x=(0..256).map(|i|std::array::from_fn(|j|(i as f64*0.031+j as f64).sin())).collect::<Vec<_>>();
        let table=DelayTable::new(&[-100.,300.],&[[8.3;6];2],&[[0.;6];2]).unwrap();
        let grid=SampleGrid{start_s:0.,cadence_s:1.,generation:2,observable:Observable::Phase,degree:15,workers:1};
        let a=michelson_xyz(&x,&table,grid).unwrap();
        let b=michelson_xyz(&x,&table,SampleGrid{workers:4,..grid}).unwrap();
        assert!(!a[0].valid.iter().any(|x|*x));
        assert!(a[128].valid.iter().all(|x|*x));
        for (r,s) in a.iter().zip(b){assert_eq!(r.valid,s.valid);assert_eq!(r.xyz.map(f64::to_bits),s.xyz.map(f64::to_bits));}
    }
}
