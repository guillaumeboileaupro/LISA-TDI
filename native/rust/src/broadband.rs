// SPDX-License-Identifier: GPL-3.0-only
//! Native moving-arm two-polarization response; bounded worker memory.
use crate::{cross,dot,finite,unit,Error,C_M_S};
use crate::orbit::{Constellation,LightCone,Vector};
use crate::retarded::paths;
use std::thread;

type Pair=[f64;2];
type Coeff=[Pair;4];

pub struct SampledStrain {
    start:f64,
    dt:f64,
    coeff:Vec<Coeff>,
}

fn finite_pair(x:Pair)->bool{x.iter().all(|v|v.is_finite())}

impl SampledStrain {
    pub fn new(h:&[Pair],start:f64,dt:f64,derivatives:Option<&[Pair]>)->Result<Self,Error>{
        let n=h.len();
        if n<3 || !start.is_finite() || !dt.is_finite() || dt<=0.
            || !h.iter().all(|&x|finite_pair(x)){return Err(Error::InvalidInput);}
        let generated;
        let m=match derivatives{
            Some(m)=>{
                if m.len()!=n || !m.iter().all(|&x|finite_pair(x)){return Err(Error::InvalidInput);}
                m
            }
            None=>{
                generated=(0..n).map(|i|std::array::from_fn(|j|{
                    // Second-order one-sided endpoint and centered interior
                    // differences, grouping differences to avoid DC cancellation.
                    if i==0 {(3.*(h[1][j]-h[0][j])-(h[2][j]-h[1][j]))/(2.*dt)}
                    else if i==n-1 {(3.*(h[i][j]-h[i-1][j])-(h[i-1][j]-h[i-2][j]))/(2.*dt)}
                    else {(h[i+1][j]-h[i-1][j])/(2.*dt)}
                })).collect::<Vec<Pair>>();
                &generated
            }
        };
        let mut coeff=Vec::with_capacity(n-1);
        for i in 0..n-1{
            let b=m[i].map(|v|dt*v);
            let d=std::array::from_fn::<_,2,_>(|j|h[i+1][j]-h[i][j]);
            let c=std::array::from_fn(|j|3.*d[j]-2.*b[j]-dt*m[i+1][j]);
            let e=std::array::from_fn(|j|-2.*d[j]+b[j]+dt*m[i+1][j]);
            let row=[h[i],b,c,e];
            if !row.iter().all(|&x|finite_pair(x)){return Err(Error::NonFinite);}
            coeff.push(row);
        }
        Ok(Self{start,dt,coeff})
    }
    /// Exact secant of the piecewise cubic; derivative limit at zero duration.
    /// None denotes absent sample support, not an extrapolation.
    pub fn mean_derivative(&self,right:f64,duration:f64)->Result<Option<Pair>,Error>{
        let q=(right-self.start)/self.dt;
        let d=duration/self.dt;
        let left=q-d;
        let n=self.coeff.len();
        if !q.is_finite() || !d.is_finite() || d<0. || left<0. || q>n as f64{
            return Ok(None);
        }
        let i=(q as usize).min(n-1);
        let j=(left as usize).min(n-1);
        let u=q-i as f64;
        let v=left-j as f64;
        let c=&self.coeff[i]; let a=&self.coeff[j];
        let secant=|k:&Coeff,x:f64,y:f64,p:usize|k[1][p]+k[2][p]*(x+y)+k[3][p]*(x*x+x*y+y*y);
        let eval=|k:&Coeff,x:f64,p:usize|((k[3][p]*x+k[2][p])*x+k[1][p])*x+k[0][p];
        let mean=std::array::from_fn(|p|{
            let value=if i==j{secant(c,u,v,p)}
            else if i==j+1{
                let w=(u/d).clamp(0.,1.);
                w*secant(c,u,0.,p)+(1.-w)*secant(a,1.,v,p)
            }else{(eval(c,u,p)-eval(a,v,p))/d};
            value/self.dt
        });
        if !finite_pair(mean){return Err(Error::NonFinite);}
        Ok(Some(mean))
    }
}

#[derive(Clone,Copy)]
pub struct Frame { u:Vector,v:Vector,k:Vector }

impl Frame {
    pub(crate) fn vectors(self) -> (Vector,Vector,Vector) { (self.u,self.v,self.k) }
    pub fn new(u:Vector,v:Vector,k:Vector)->Result<Self,Error>{
        if !unit(u)||!unit(v)||!unit(k)||dot(u,v).abs()>1e-12
            || dot(u,k).abs()>1e-12 || dot(v,k).abs()>1e-12
            || cross(u,v).iter().zip(k).any(|(a,b)|(a-b).abs()>1e-12){
            return Err(Error::InvalidInput);
        }
        Ok(Self{u,v,k})
    }
}

fn one_link(t:f64,cone:LightCone,frame:Frame,strain:&SampledStrain)->Result<Option<f64>,Error>{
    let n=cone.direction;
    let nu=dot(n,frame.u);
    let nv=dot(n,frame.v);
    let nk:Vector=std::array::from_fn(|i|n[i]-frame.k[i]);
    let delta=cone.tau_s*dot(nk,nk)/2.;
    let right=t-dot(cone.receiver_m,frame.k)/C_M_S;
    if !right.is_finite() || !delta.is_finite(){return Err(Error::NonFinite);}
    let Some(mean)=strain.mean_derivative(right,delta)? else{return Ok(None);};
    let y=-cone.tau_s/2.*((nu*nu-nv*nv)*mean[0]+2.*nu*nv*mean[1]);
    if !y.is_finite(){return Err(Error::NonFinite);}
    Ok(Some(y))
}

#[derive(Clone,Copy,Debug)]
pub struct ResponseRow<const N:usize>{
    pub values:[f64;N],
    pub valid:[bool;N],
}

fn parallel<const N:usize>(times:&[f64],workers:usize,
        row:impl Fn(f64)->Result<ResponseRow<N>,Error>+Sync)->Result<Vec<ResponseRow<N>>,Error>{
    if times.is_empty() || !times.iter().all(|v|v.is_finite()) || workers==0 || workers>256{
        return Err(Error::InvalidInput);
    }
    let stride=times.len().div_ceil(workers.min(times.len()));
    thread::scope(|scope|{
        let jobs=times.chunks(stride).map(|chunk|{
            let row=&row;
            scope.spawn(move || chunk.iter().map(|&t|row(t)).collect::<Result<Vec<_>,_>>())
        }).collect::<Vec<_>>();
        let mut out=Vec::new();
        out.try_reserve_exact(times.len()).map_err(|_|Error::Allocation)?;
        for job in jobs{out.extend(job.join().map_err(|_|Error::Worker)??);}
        Ok(out)
    })
}

/// Six sender-receiver links in the common declared LINKS ordering.
pub fn link_response(geometry:&Constellation,strain:&SampledStrain,frame:Frame,
        times:&[f64],workers:usize)->Result<Vec<ResponseRow<6>>,Error>{
    parallel(times,workers,|t|{
        let mut row=ResponseRow{values:[f64::NAN;6],valid:[false;6]};
        for link in 0..6{
            if let Some(y)=one_link(t,geometry.light_cone(link,t)?,frame,strain)?{
                row.values[link]=y;row.valid[link]=true;
            }
        }
        Ok(row)
    })
}

/// Direct response on retarded paths, not interpolation of intermediate link
/// measurements. Each worker keeps only one row of XYZ and the beam prefix.
pub fn xyz_response(geometry:&Constellation,strain:&SampledStrain,frame:Frame,
        times:&[f64],generation:usize,workers:usize)->Result<Vec<ResponseRow<3>>,Error>{
    let paths=paths(generation)?;
    parallel(times,workers,|t|{
        let mut row=ResponseRow{values:[0.;3],valid:[true;3]};
        for (i,beams) in paths.iter().enumerate(){
            for (b,beam) in beams.iter().enumerate(){
                let sign=if b==0{1.}else{-1.};
                let (mut offset,mut jac)=(0.,1.);
                for &link in beam.iter().take(4*generation){
                    let q=t-offset;
                    let cone=geometry.light_cone(link,q)?;
                    if let Some(y)=one_link(q,cone,frame,strain)?{row.values[i]+=sign*jac*y;}
                    else{row.valid[i]=false;}
                    offset+=cone.tau_s;
                    jac*=1.-cone.rate;
                    if !offset.is_finite() || !jac.is_finite(){return Err(Error::NonFinite);}
                }
            }
            if !row.valid[i]{row.values[i]=f64::NAN;}
            else if !row.values[i].is_finite(){return Err(Error::NonFinite);}
        }
        Ok(row)
    })
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn cubic_secants_and_support(){
        let h=|q:f64|[q.powi(3)-2.*q,2.*q*q+3.];
        let m=|q:f64|[3.*q*q-2.,4.*q];
        let times=(-3..=3).map(|i|i as f64).collect::<Vec<_>>();
        let h=times.iter().map(|&q|h(q)).collect::<Vec<_>>();
        let deriv=times.iter().map(|&q|m(q)).collect::<Vec<_>>();
        let s=SampledStrain::new(&h,-3.,1.,Some(&deriv)).unwrap();
        for (q,d) in [(-0.02,0.03),(0.,1e-13),(0.9,0.2),(1.3,1.2),(2.4,3.8),(3.,0.)]{
            let v=s.mean_derivative(q,d).unwrap().unwrap();
            assert!((v[0]-(3.*q*q-3.*q*d+d*d-2.)).abs()<2e-14);
            assert!((v[1]-(4.*q-2.*d)).abs()<2e-14);
        }
        assert!(s.mean_derivative(3.1,0.1).unwrap().is_none());
        assert!(s.mean_derivative(-3.,0.1).unwrap().is_none());
    }
    #[test]
    fn exact_quadratic_with_estimated_derivatives(){
        let h=(0..5).map(|i|[(i*i) as f64,3.]).collect::<Vec<_>>();
        let s=SampledStrain::new(&h,0.,1.,None).unwrap();
        for (q,d) in [(0.,0.),(1.,0.1),(2.3,1.2),(4.,0.)]{
            let v=s.mean_derivative(q,d).unwrap().unwrap();
            assert!((v[0]-(2.*q-d)).abs()<1e-14);
            assert_eq!(v[1],0.);
        }
    }
}
