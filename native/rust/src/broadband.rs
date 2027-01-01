// SPDX-License-Identifier: GPL-3.0-only
//! Native moving-arm two-polarization response; bounded worker memory.
use crate::{cross,dot,unit,Error,C_M_S};
use crate::orbit::{Constellation,LightCone,Vector};
use crate::retarded::paths;
use std::thread;

type Pair=[f64;2];
type Coeff=[Pair;4];

pub struct SampledStrain {
    start:f64,
    dt:f64,
    coeff:Vec<Coeff>,
    /// Integral of whole cells in units of the cadence, for `mean`.
    integral:Vec<Pair>,
    /// Index of the first cell held, and number of cells of the whole record.
    first:usize,
    cells:usize,
}

fn finite_pair(x:Pair)->bool{x.iter().all(|v|v.is_finite())}

impl SampledStrain {
    pub fn new(h:&[Pair],start:f64,dt:f64,derivatives:Option<&[Pair]>)->Result<Self,Error>{
        Self::window(h,start,dt,derivatives,0,h.len())
    }
    /// Part of a record of `total` samples; `h` starts at sample `origin`.
    /// Results are those of the whole record bit for bit. A query that needs
    /// other samples of the record gives `Error::Window`.
    pub fn window(h:&[Pair],start:f64,dt:f64,derivatives:Option<&[Pair]>,
            origin:usize,total:usize)->Result<Self,Error>{
        let n=h.len();
        if n<3 || total<n || origin>total-n || !start.is_finite() || !dt.is_finite() || dt<=0.
            || !h.iter().all(|&x|finite_pair(x))
            || derivatives.is_some_and(|m|m.len()!=n || !m.iter().all(|&x|finite_pair(x))){
            return Err(Error::InvalidInput);
        }
        let (head,tail)=(origin==0,origin+n==total);
        let slope=|i:usize|->Pair{match derivatives{
            Some(m)=>m[i],
            None=>std::array::from_fn(|j|{
                // Second-order one-sided endpoint and centered interior
                // differences, grouping differences to avoid DC cancellation.
                if i==0 {(3.*(h[1][j]-h[0][j])-(h[2][j]-h[1][j]))/(2.*dt)}
                else if i==n-1 {(3.*(h[i][j]-h[i-1][j])-(h[i-1][j]-h[i-2][j]))/(2.*dt)}
                else {(h[i+1][j]-h[i-1][j])/(2.*dt)}
            }),
        }};
        // An estimated derivative inside the record needs both neighbours.
        let low=usize::from(derivatives.is_none() && !head);
        let high=n-1-usize::from(derivatives.is_none() && !tail);
        let size=high.saturating_sub(low);
        let (mut coeff,mut integral)=(Vec::new(),Vec::new());
        coeff.try_reserve_exact(size).map_err(|_|Error::Allocation)?;
        integral.try_reserve_exact(size).map_err(|_|Error::Allocation)?;
        for i in low..high{
            let (left,right)=(slope(i),slope(i+1));
            let b=left.map(|v|dt*v);
            let d=std::array::from_fn::<_,2,_>(|j|h[i+1][j]-h[i][j]);
            let c=std::array::from_fn(|j|3.*d[j]-2.*b[j]-dt*right[j]);
            let e=std::array::from_fn(|j|-2.*d[j]+b[j]+dt*right[j]);
            let row=[h[i],b,c,e];
            let whole:Pair=std::array::from_fn(|p|h[i][p]+b[p]/2.+c[p]/3.+e[p]/4.);
            if !row.iter().all(|&x|finite_pair(x)) || !finite_pair(whole){return Err(Error::NonFinite);}
            coeff.push(row);
            integral.push(whole);
        }
        Ok(Self{start,dt,coeff,integral,first:origin+low,cells:total-1})
    }
    /// Position in `coeff` of a cell of the record.
    fn cell(&self,i:usize)->Result<usize,Error>{
        i.checked_sub(self.first).filter(|&i|i<self.coeff.len()).ok_or(Error::Window)
    }
    pub(crate) fn start(&self)->f64{self.start}
    /// Mean of the interpolant over [right-duration,right]; h(right) at zero
    /// duration. None denotes absent sample support, not an extrapolation.
    pub fn mean(&self,right:f64,duration:f64)->Result<Option<Pair>,Error>{
        let q=(right-self.start)/self.dt;
        let d=duration/self.dt;
        let left=q-d;
        let n=self.cells;
        if !q.is_finite() || !d.is_finite() || d<0. || left<0. || q>n as f64{
            return Ok(None);
        }
        let i=(q as usize).min(n-1);
        let j=(left as usize).min(n-1);
        let (u,v)=(q-i as f64,left-j as f64);
        let (ci,cj)=(self.cell(i)?,self.cell(j)?);
        let average=|k:&Coeff,x:f64,y:f64,p:usize|k[0][p]+k[1][p]*(x+y)/2.
            +k[2][p]*(x*x+x*y+y*y)/3.+k[3][p]*(x+y)*(x*x+y*y)/4.;
        let mean=std::array::from_fn(|p|if i==j{average(&self.coeff[ci],u,v,p)}else{
            // Lengths of the partial and whole cells, never a small difference.
            let length=u+(i-j-1) as f64+(1.-v);
            let whole=self.integral[cj+1..ci].iter().map(|x|x[p]).sum::<f64>();
            (u*average(&self.coeff[ci],u,0.,p)+(1.-v)*average(&self.coeff[cj],1.,v,p)+whole)/length
        });
        if !finite_pair(mean){return Err(Error::NonFinite);}
        Ok(Some(mean))
    }
    /// Exact secant of the piecewise cubic; derivative limit at zero duration.
    /// None denotes absent sample support, not an extrapolation.
    pub fn mean_derivative(&self,right:f64,duration:f64)->Result<Option<Pair>,Error>{
        let q=(right-self.start)/self.dt;
        let d=duration/self.dt;
        let left=q-d;
        let n=self.cells;
        if !q.is_finite() || !d.is_finite() || d<0. || left<0. || q>n as f64{
            return Ok(None);
        }
        let i=(q as usize).min(n-1);
        let j=(left as usize).min(n-1);
        let u=q-i as f64;
        let v=left-j as f64;
        let c=&self.coeff[self.cell(i)?]; let a=&self.coeff[self.cell(j)?];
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
    links_of(geometry,times,workers,|_,t,cone|one_link(t,cone,frame,strain))
}

/// Link index, reception time and light cone to one link value.
pub(crate) trait LinkValue:Fn(usize,f64,LightCone)->Result<Option<f64>,Error>+Sync{}
impl<F:Fn(usize,f64,LightCone)->Result<Option<f64>,Error>+Sync> LinkValue for F{}

pub(crate) fn links_of(geometry:&Constellation,times:&[f64],workers:usize,
        value:impl LinkValue)->Result<Vec<ResponseRow<6>>,Error>{
    parallel(times,workers,|t|{
        let mut row=ResponseRow{values:[f64::NAN;6],valid:[false;6]};
        for link in 0..6{
            if let Some(y)=value(link,t,geometry.light_cone(link,t)?)?{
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
    xyz_of(geometry,times,generation,workers,|_,t,cone|one_link(t,cone,frame,strain))
}

pub(crate) fn xyz_of(geometry:&Constellation,times:&[f64],generation:usize,workers:usize,
        value:impl LinkValue)->Result<Vec<ResponseRow<3>>,Error>{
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
                    if let Some(y)=value(link,q,cone)?{row.values[i]+=sign*jac*y;}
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
            let p=q-d;
            let mean=s.mean(q,d).unwrap().unwrap();
            assert!((mean[0]-((q+p)*(q*q+p*p)/4.-(q+p))).abs()<2e-14);
            assert!((mean[1]-(2.*(q*q+q*p+p*p)/3.+3.)).abs()<2e-14);
        }
        assert!(s.mean_derivative(3.1,0.1).unwrap().is_none());
        assert!(s.mean_derivative(-3.,0.1).unwrap().is_none());
    }
    #[test]
    fn windows_change_no_bit_and_report_missing_samples(){
        let h=(0..60).map(|i|[(i as f64*0.7).sin(),(i as f64*0.3).cos()]).collect::<Vec<_>>();
        let m=(0..60).map(|i|[(i as f64*0.7).cos(),(i as f64*0.3).sin()]).collect::<Vec<_>>();
        for derivatives in [None,Some(&m[..])]{
            let whole=SampledStrain::new(&h,-7.,0.3,derivatives).unwrap();
            for (a,b) in [(0,25),(20,45),(37,60)]{
                let part=SampledStrain::window(&h[a..b],-7.,0.3,derivatives.map(|m|&m[a..b]),a,60).unwrap();
                for (x,y) in [(15.3,0.),(15.3,14.2),(3.1,3.1),(30.9,0.5),(40.7,13.),(59.,17.5),(59.1,1.),(0.2,0.5)]{
                    let (q,d)=(-7.+0.3*x,0.3*y);
                    for f in [SampledStrain::mean,SampledStrain::mean_derivative]{
                        let expected=f(&whole,q,d).unwrap();
                        let inside=x-y>=a as f64+1. && x<=b as f64-2.;
                        match f(&part,q,d){
                            Ok(v)=>assert_eq!(v.map(|v|v.map(f64::to_bits)),expected.map(|v|v.map(f64::to_bits))),
                            Err(e)=>assert!(e==Error::Window && !inside && expected.is_some()),
                        }
                    }
                }
            }
        }
        assert!(SampledStrain::window(&h,0.,1.,None,1,60).is_err());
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
