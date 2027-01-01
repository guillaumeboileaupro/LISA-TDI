// SPDX-License-Identifier: GPL-3.0-only
//! Light times with Shapiro delay, proper clocks and pseudoranges, at order
//! 1/c^2 in the barycentric frame, in TCB. Same model as relativistic.py.
use crate::orbit::{Constellation, Orbit, Vector};
use crate::retarded::{parallel_rows, LINKS};
use crate::{dot, Error, C_M_S};

fn sub(a:Vector,b:Vector)->Vector {std::array::from_fn(|i|a[i]-b[i])}
fn norm(a:Vector)->f64 {dot(a,a).sqrt()}

/// Point mass: GM in m^3/s^2 and its orbit in the frame of the spacecraft.
pub struct Body {pub gm:f64,pub orbit:Orbit}

fn check(bodies:&[Body])->Result<(),Error>{
    if bodies.is_empty() || !bodies.iter().all(|b|b.gm.is_finite() && b.gm>0.){return Err(Error::InvalidInput);}
    Ok(())
}

#[derive(Clone,Copy,Debug)]
pub struct LightTime {pub shapiro_s:f64,pub tau_s:f64,pub rate:f64}

/// Light time of one link at TCB reception time, and its time derivative.
///
/// Bodies stay fixed during the flight. The emitter moves during the Shapiro
/// delay, hence the division by 1-closing. The rate leaves out the drift of
/// that factor: below 1e-18 for LISA, against rates of 1e-8.
pub fn light_time(geometry:&Constellation,bodies:&[Body],link:usize,time:f64)->Result<LightTime,Error>{
    let cone=geometry.light_cone(link,time)?;
    let (s,r)=LINKS[link];
    let flat=1.-cone.rate;
    let (emitter,vs)=geometry.state(s-1,time-cone.tau_s)?;
    let (receiver,vr)=geometry.state(r-1,time)?;
    let line=sub(receiver,emitter);
    let distance=norm(line);
    let stretch=dot(line,sub(vr,vs.map(|v|v*flat)))/distance;
    let (mut delay,mut drift)=(0.,0.);
    for body in bodies{
        let (place,speed)=body.orbit.state(time-cone.tau_s/2.)?;
        let speed=speed.map(|v|v*(1.-cone.rate/2.));
        let (a,b)=(sub(emitter,place),sub(receiver,place));
        let (ra,rb)=(norm(a),norm(b));
        let near=ra+rb;
        let scale=2.*body.gm/(C_M_S*C_M_S*C_M_S);
        delay+=scale*(2.*distance/(near-distance)).ln_1p();
        // d ln((near+distance)/(near-distance))/dt
        let approach=dot(a,sub(vs.map(|v|v*flat),speed))/ra+dot(b,sub(vr,speed))/rb;
        drift+=scale*2.*(near*stretch-distance*approach)/((near-distance)*(near+distance));
    }
    let open=1.-dot(line,vs)/(distance*C_M_S);
    let out=LightTime{shapiro_s:delay,tau_s:cone.tau_s+delay/open,rate:cone.rate+drift/open};
    if !out.tau_s.is_finite() || !out.rate.is_finite() || out.rate>=1. || open<=0.{return Err(Error::NonFinite);}
    Ok(out)
}

/// Ten-point Gauss-Legendre nodes and weights on [-1, 1].
fn gauss()->[(f64,f64);10]{
    std::array::from_fn(|i|{
        let mut x=(std::f64::consts::PI*(i as f64+0.75)/10.5).cos();
        let mut slope=1.;
        for _ in 0..8{
            let (mut before,mut p)=(1.,x);
            for k in 2..=10{
                let k=k as f64;
                (before,p)=(p,((2.*k-1.)*x*p-(k-1.)*before)/k);
            }
            slope=10.*(x*p-before)/(x*x-1.);
            x-=p/slope;
        }
        (x,2./((1.-x*x)*slope*slope))
    })
}

/// Proper time minus TCB of one spacecraft, zero at a chosen TCB time.
struct Clock {cumulative:Vec<f64>,zero:f64}
pub struct Clocks {edges:Vec<f64>,nodes:[(f64,f64);10],clocks:[Clock;3]}

impl Clocks{
    pub fn new(geometry:&Constellation,bodies:&[Body],zero_s:f64,start_s:f64,stop_s:f64,panel_s:f64)
        ->Result<Self,Error>{
        check(bodies)?;
        let count=((stop_s-start_s)/panel_s).ceil();
        if !(start_s<=zero_s && zero_s<=stop_s && start_s<stop_s && panel_s>0. && count<=1e7){
            return Err(Error::InvalidInput);
        }
        let count=count as usize;
        let step=(stop_s-start_s)/count as f64;
        let mut edges=(0..=count).map(|i|start_s+step*i as f64).collect::<Vec<_>>();
        edges[count]=stop_s;
        let empty=||Clock{cumulative:vec![0.;count+1],zero:0.};
        let mut out=Self{edges,nodes:gauss(),clocks:[empty(),empty(),empty()]};
        for s in 0..3{
            let mut sum=0.;
            for i in 0..count{
                sum+=out.integral(geometry,bodies,s,out.edges[i],out.edges[i+1])?;
                out.clocks[s].cumulative[i+1]=sum;
            }
            out.clocks[s].zero=out.deviation(geometry,bodies,s,zero_s)?;
        }
        Ok(out)
    }

    /// d(proper-TCB)/dt = -(sum GM/r + v^2/2)/c^2.
    pub fn rate(geometry:&Constellation,bodies:&[Body],spacecraft:usize,time:f64)->Result<f64,Error>{
        let (x,v)=geometry.state(spacecraft,time)?;
        let mut potential=0.;
        for body in bodies{potential+=body.gm/norm(sub(x,body.orbit.state(time)?.0));}
        Ok(-(potential+dot(v,v)/2.)/(C_M_S*C_M_S))
    }

    fn integral(&self,geometry:&Constellation,bodies:&[Body],s:usize,left:f64,right:f64)->Result<f64,Error>{
        let half=(right-left)/2.;
        let mut sum=0.;
        for (x,w) in self.nodes{sum+=w*Self::rate(geometry,bodies,s,left+half*(1.+x))?;}
        Ok(half*sum)
    }

    pub fn deviation(&self,geometry:&Constellation,bodies:&[Body],s:usize,time:f64)->Result<f64,Error>{
        let last=self.edges.len()-1;
        if !(time>=self.edges[0] && time<=self.edges[last]){return Err(Error::InvalidInput);}
        let i=(self.edges.partition_point(|e|*e<=time)-1).min(last-1);
        Ok(self.clocks[s].cumulative[i]+self.integral(geometry,bodies,s,self.edges[i],time)?-self.clocks[s].zero)
    }
}

/// Per reception time, six links each: Shapiro delay, light time, its rate.
pub fn light_times(geometry:&Constellation,bodies:&[Body],times:&[f64],workers:usize)->Result<Vec<[f64;18]>,Error>{
    check(bodies)?;
    if times.is_empty() || workers==0 || workers>256{return Err(Error::InvalidInput);}
    parallel_rows(0,times.len(),workers,|i|{
        let mut out=[0.;18];
        for link in 0..6{
            let l=light_time(geometry,bodies,link,times[i])?;
            out[link]=l.shapiro_s;out[6+link]=l.tau_s;out[12+link]=l.rate;
        }
        Ok(out)
    })
}

/// Per TCB reception time: six pseudoranges, receiver proper time at reception
/// minus emitter proper time at emission, then the three clock deviations.
pub fn pseudoranges(geometry:&Constellation,bodies:&[Body],clocks:&Clocks,times:&[f64],workers:usize)
    ->Result<Vec<[f64;9]>,Error>{
    check(bodies)?;
    if times.is_empty() || workers==0 || workers>256{return Err(Error::InvalidInput);}
    parallel_rows(0,times.len(),workers,|i|{
        let t=times[i];
        let mut out=[0.;9];
        for s in 0..3{out[6+s]=clocks.deviation(geometry,bodies,s,t)?;}
        for (link,&(s,r)) in LINKS.iter().enumerate(){
            let tau=light_time(geometry,bodies,link,t)?.tau_s;
            out[link]=tau+out[5+r]-clocks.deviation(geometry,bodies,s-1,t-tau)?;
        }
        Ok(out)
    })
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn quadrature_is_exact_to_degree_nineteen(){
        for n in 0..10{
            let sum=gauss().iter().map(|(x,w)|w*x.powi(2*n)).sum::<f64>();
            let error=(sum-2./(2*n+1) as f64).abs();
            assert!(error<4e-15,"{n} {error:e}");
        }
    }
    #[test]
    fn radial_link_and_static_clock(){
        // Spacecraft at rest on one line with the mass: closed forms.
        let t=vec![-1e4,-3e3,3e3,1e4];
        let fixed=|p:Vector|Orbit::new(t.clone(),vec![p;4],vec![[0.;3];4]).unwrap();
        let (gm,a,b)=(1.3e20,1.5e11,1.525e11);
        let g=Constellation::new([fixed([a,0.,0.]),fixed([b,0.,0.]),fixed([a,2.5e9,0.])]);
        let bodies=[Body{gm,orbit:fixed([0.;3])}];
        let l=light_time(&g,&bodies,0,10.).unwrap();
        let expected=2.*gm/C_M_S.powi(3)*(b/a).ln();
        assert!((l.shapiro_s/expected-1.).abs()<1e-13 && l.rate==0.);
        assert!((l.tau_s-(b-a)/C_M_S-expected).abs()<2e-15);
        let clocks=Clocks::new(&g,&bodies,50.,-9e3,9e3,700.).unwrap();
        let d=clocks.deviation(&g,&bodies,1,4321.).unwrap();
        assert!((d+gm/(b*C_M_S*C_M_S)*(4321.-50.)).abs()<1e-19);
        assert!(clocks.deviation(&g,&bodies,1,9.1e3).is_err());
        assert!(Clocks::new(&g,&bodies,1e4,-9e3,9e3,700.).is_err());
        assert!(light_times(&g,&[],&[0.],1).is_err());
    }
}
