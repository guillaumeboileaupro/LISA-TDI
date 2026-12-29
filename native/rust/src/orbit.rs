// SPDX-License-Identifier: GPL-3.0-only
//! Degree-seven Hermite state interpolation and retarded Euclidean light cones.
use crate::{dot, finite, Error, C_M_S};
use crate::retarded::LINKS;

pub type Vector = [f64;3];

fn sub(a:Vector,b:Vector)->Vector {std::array::from_fn(|i|a[i]-b[i])}
fn norm(a:Vector)->f64 {dot(a,a).sqrt()}

#[derive(Clone,Copy)]
struct Segment {
    anchor: Vector,
    nodes: [f64;8],
    coeff: [Vector;8],
}

pub struct Orbit {
    times: Vec<f64>,
    positions: Vec<Vector>,
    velocities: Vec<Vector>,
    segments: Vec<Segment>,
}

impl Orbit {
    /// Local four-state confluent Newton divided differences. Repeated nodes
    /// encode velocity in the dimensionless local interval variable.
    pub fn new(times:Vec<f64>, positions:Vec<Vector>, velocities:Vec<Vector>)->Result<Self,Error>{
        let n=times.len();
        if n<4 || positions.len()!=n || velocities.len()!=n
            || !times.iter().all(|x|x.is_finite())
            || !times.windows(2).all(|p|p[1]>p[0] && (p[1]-p[0]).is_finite())
            || !positions.iter().all(|&p|finite(p))
            || !velocities.iter().all(|&v|finite(v) && norm(v)<C_M_S) {
            return Err(Error::InvalidInput);
        }
        let mut segments=Vec::with_capacity(n-1);
        for i in 0..n-1 {
            let h=times[i+1]-times[i];
            let k=i.saturating_sub(1).min(n-4);
            let mut z=[0.;8];
            let mut dd=[[0.;3];8];
            for j in 0..4 {
                let u=(times[k+j]-times[i])/h;
                let p=sub(positions[k+j],positions[i]);
                z[2*j]=u; z[2*j+1]=u;
                dd[2*j]=p; dd[2*j+1]=p;
            }
            // In-place backward updates preserve the previous column.
            for order in 1..8 {
                for j in (order..8).rev() {
                    dd[j]=if order==1 && j%2==1 {
                        velocities[k+j/2].map(|v|h*v)
                    }else{
                        let denom=z[j]-z[j-order];
                        if !denom.is_finite() || denom<=0. {return Err(Error::InvalidInput);}
                        sub(dd[j],dd[j-1]).map(|v|v/denom)
                    };
                }
            }
            if !z.iter().all(|x|x.is_finite()) || !dd.iter().all(|&c|finite(c)){
                return Err(Error::NonFinite);
            }
            segments.push(Segment{anchor:positions[i],nodes:z,coeff:dd});
        }
        Ok(Self{times,positions,velocities,segments})
    }

    pub fn state(&self,time:f64)->Result<(Vector,Vector),Error>{
        if !time.is_finite() || time<self.times[0] || time>self.times[self.times.len()-1]{
            return Err(Error::InvalidInput);
        }
        let knot=self.times.partition_point(|v|*v<=time)-1;
        if time==self.times[knot] {return Ok((self.positions[knot],self.velocities[knot]));}
        let segment=&self.segments[knot];
        let h=self.times[knot+1]-self.times[knot];
        let q=(time-self.times[knot])/h;
        let mut p=segment.coeff[7];
        let mut v=[0.;3];
        // Horner evaluation and derivative in Newton form.
        for j in (0..7).rev(){
            let u=q-segment.nodes[j];
            for a in 0..3{
                v[a]=v[a]*u+p[a];
                p[a]=p[a]*u+segment.coeff[j][a];
            }
        }
        for a in 0..3{p[a]+=segment.anchor[a];v[a]/=h;}
        if !finite(p) || !finite(v) || norm(v)>=C_M_S{return Err(Error::NonFinite);}
        Ok((p,v))
    }
}

pub struct Constellation { spacecraft:[Orbit;3] }

#[derive(Clone,Copy,Debug)]
pub struct LightCone {
    pub tau_s:f64,
    pub rate:f64,
    pub receiver_m:Vector,
    pub direction:Vector,
}

impl Constellation {
    pub fn new(spacecraft:[Orbit;3])->Self{Self{spacecraft}}

    pub fn state(&self,index:usize,time:f64)->Result<(Vector,Vector),Error>{
        self.spacecraft.get(index).ok_or(Error::InvalidInput)?.state(time)
    }

    pub fn light_cone(&self,link:usize,time:f64)->Result<LightCone,Error>{
        let (s,r)=*LINKS.get(link).ok_or(Error::InvalidInput)?;
        let (receiver,vr)=self.state(r-1,time)?;
        let (emitter,_)=self.state(s-1,time)?;
        let mut tau=norm(sub(receiver,emitter))/C_M_S;
        if !tau.is_finite() || tau<=0. {return Err(Error::InvalidInput);}
        // Euclidean coordinate-time model; no relativistic orbit correction.
        for _ in 0..12 {
            let (emitter,_)=self.state(s-1,time-tau)?;
            let next=norm(sub(receiver,emitter))/C_M_S;
            if !next.is_finite() || next<=0. {return Err(Error::InvalidInput);}
            if (next-tau).abs()<2e-12{
                // Re-evaluate the direction at the accepted retarded time.
                let (emit,vs)=self.state(s-1,time-next)?;
                let separation=sub(receiver,emit);
                let distance=norm(separation);
                if !distance.is_finite() || distance<=0. {return Err(Error::InvalidInput);}
                let n=separation.map(|x|x/distance);
                let denom=C_M_S-dot(n,vs);
                let rate=dot(n,sub(vr,vs))/denom;
                if !rate.is_finite() || rate>=1. || denom<=0. {return Err(Error::InvalidInput);}
                return Ok(LightCone{tau_s:next,rate,receiver_m:receiver,direction:n});
            }
            tau=next;
        }
        Err(Error::InvalidInput)
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn exact_polynomial_positions_and_velocities(){
        let t=vec![-3_f64,-1.,2.,3.,5.,8.];
        let pos=|x:f64|[x.powi(7)+2.*x.powi(3),x.powi(4)-3.*x,2.-x.powi(6)];
        let vel=|x:f64|[7.*x.powi(6)+6.*x*x,4.*x.powi(3)-3.,-6.*x.powi(5)];
        let orbit=Orbit::new(t.clone(),t.iter().map(|&x|pos(x)).collect(),
                             t.iter().map(|&x|vel(x)).collect()).unwrap();
        for i in 0..137{
            let q=-3.+11.*i as f64/136.;
            let (p,v)=orbit.state(q).unwrap();
            for j in 0..3{
                assert!((p[j]-pos(q)[j]).abs()<2e-8+1e-10*pos(q)[j].abs());
                assert!((v[j]-vel(q)[j]).abs()<2e-8+1e-10*vel(q)[j].abs());
            }
        }
        assert!(orbit.state(9.).is_err());
    }
    #[test]
    fn affine_light_cone(){
        let t=vec![-200.,-50.,50.,200.];
        let speed=12000.;
        let distance=2.5e9;
        let one=Orbit::new(t.clone(),t.iter().map(|&x|[speed*x,0.,0.]).collect(),
                           vec![[speed,0.,0.];4]).unwrap();
        let static_orbit=|p|Orbit::new(t.clone(),vec![p;4],vec![[0.;3];4]).unwrap();
        let model=Constellation::new([one,static_orbit([distance,0.,0.]),static_orbit([0.,distance,0.])]);
        let q=10.;
        let a=model.light_cone(0,q).unwrap();
        assert!((a.tau_s-(distance-speed*q)/(C_M_S-speed)).abs()<2e-12);
        assert!((a.rate+speed/(C_M_S-speed)).abs()<1e-15);
        assert!((a.tau_s-model.light_cone(1,q).unwrap().tau_s).abs()>1e-4);
        assert!(model.light_cone(0,-200.).is_err());
    }
}
