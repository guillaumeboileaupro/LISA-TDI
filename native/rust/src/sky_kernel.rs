// SPDX-License-Identifier: GPL-3.0-only
//! Response of all path terms to a block of sky directions, four terms at a
//! time. Geometry is prepared once per direction, then used for every
//! frequency. Same equation as crate::directional_response, the scalar
//! reference: results agree to rounding, and do not depend on the CPU type.
use crate::{dot, Complex, Error, PathTerm, SkyNode, C_M_S};
use std::f64::consts::PI;

pub(crate) const BLOCK:usize=64;
pub(crate) type Response=[[Complex;2];3];
const LANES:usize=4;
type Lanes=[f64;LANES];

/// Four terms of one channel. Times are in seconds.
#[derive(Clone,Copy)]
struct Quad {centre_s:Lanes,half_s:Lanes,plus:Lanes,cross:Lanes}

pub(crate) struct Block {quads:Vec<Quad>,ends:[usize;3]}

#[inline(always)]
fn map(f:impl Fn(usize)->f64)->Lanes {[f(0),f(1),f(2),f(3)]}

/// Sine and cosine of 2 pi x, for |x| below 2^50. The reduction to an eighth
/// of a turn is exact; polynomials are the fdlibm kernels on [-pi/4, pi/4].
#[inline(always)]
pub(crate) fn turns(x:Lanes)->(Lanes,Lanes){
    const ROUND:f64=6755399441055744.; // 1.5 * 2^52, rounds to an integer.
    const S:[f64;6]=[-1.66666666666666324348e-01,8.33333333332248946124e-03,-1.98412698298579493134e-04,
        2.75573137070700676789e-06,-2.50507602534068634195e-08,1.58969099521155010221e-10];
    const C:[f64;6]=[4.16666666666666019037e-02,-1.38888888888741095749e-03,2.48015872894767294178e-05,
        -2.75573143513906633035e-07,2.08757232129817482790e-09,-1.13596475577881948265e-11];
    let quarter=map(|i|(4.*x[i]+ROUND)-ROUND);
    let a=map(|i|2.*PI*(x[i]-0.25*quarter[i]));
    let z=map(|i|a[i]*a[i]);
    let s=map(|i|a[i]+a[i]*z[i]*(S[0]+z[i]*(S[1]+z[i]*(S[2]+z[i]*(S[3]+z[i]*(S[4]+z[i]*S[5]))))));
    let c=map(|i|1.-(0.5*z[i]-z[i]*z[i]*(C[0]+z[i]*(C[1]+z[i]*(C[2]+z[i]*(C[3]+z[i]*(C[4]+z[i]*C[5])))))));
    // Quarter turns modulo four, in [-2, 2].
    let q=map(|i|quarter[i]-4.*((0.25*quarter[i]+ROUND)-ROUND));
    let odd=map(|i|q[i]*q[i]*(4.-q[i]*q[i])/3.);
    let sign_s=map(|i|if q[i]==-1. || q[i]*q[i]==4. {-1.}else{1.});
    let sign_c=map(|i|if q[i]==1. || q[i]*q[i]==4. {-1.}else{1.});
    (map(|i|sign_s[i]*if odd[i]==1. {c[i]}else{s[i]}),map(|i|sign_c[i]*if odd[i]==1. {s[i]}else{c[i]}))
}

#[inline(always)]
fn fill(block:&Block,f:f64,out:&mut [Response]){
    let size=block.ends[2];
    for (quads,response) in block.quads.chunks_exact(size).zip(out){
        let mut first=0;
        for (channel,&end) in response.iter_mut().zip(&block.ends){
            let mut sum=[[0.;LANES];4];
            for q in &quads[first..end]{
                let (s,c)=turns(map(|i|f*q.centre_s[i]));
                let (w,_)=turns(map(|i|f*q.half_s[i]));
                for i in 0..LANES{
                    let (p,x)=(w[i]*q.plus[i],w[i]*q.cross[i]);
                    sum[0][i]+=p*s[i];sum[1][i]+=p*c[i];
                    sum[2][i]+=x*s[i];sum[3][i]+=x*c[i];
                }
            }
            let total=sum.map(|v|(v[0]+v[1])+(v[2]+v[3]));
            *channel=[Complex{re:-total[0],im:-total[1]},Complex{re:-total[2],im:-total[3]}];
            first=end;
        }
    }
}

#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx2")]
fn fill_avx2(block:&Block,f:f64,out:&mut [Response]){fill(block,f,out)}

impl Block{
    /// Terms may come in any channel order; at most BLOCK directions.
    pub(crate) fn new(terms:&[PathTerm],sky:&[SkyNode])->Self{
        let empty=Quad{centre_s:[0.;LANES],half_s:[0.;LANES],plus:[0.;LANES],cross:[0.;LANES]};
        let mut quads=Vec::with_capacity(sky.len()*(terms.len()/LANES+3));
        let mut ends=[0;3];
        for node in sky{
            let start=quads.len();
            for (channel,end) in ends.iter_mut().enumerate(){
                let mut lane=LANES;
                for term in terms.iter().filter(|t|t.channel==channel){
                    if lane==LANES{quads.push(empty);lane=0;}
                    let (nu,nv)=(dot(term.direction,node.u),dot(term.direction,node.v));
                    let d=std::array::from_fn::<_,3,_>(|i|term.direction[i]-node.k[i]);
                    // -pi f J tau sinc(f delta) = -J tau sin(pi f delta)/delta;
                    // a tiny delta gives the limit without a branch.
                    let delta=(term.tau_s*dot(d,d)/2.).max(1e-30);
                    let amplitude=term.signed_jacobian*term.tau_s/delta;
                    let q=quads.last_mut().expect("a quad was just added");
                    q.centre_s[lane]=term.offset_s+dot(term.receiver_offset_m,node.k)/C_M_S+delta/2.;
                    q.half_s[lane]=delta/2.;
                    q.plus[lane]=amplitude*(nu*nu-nv*nv);
                    q.cross[lane]=amplitude*2.*nu*nv;
                    lane+=1;
                }
                *end=quads.len()-start;
            }
        }
        Self{quads,ends}
    }

    /// One response per direction, at one frequency.
    pub(crate) fn respond(&self,f:f64,out:&mut [Response])->Result<(),Error>{
        #[cfg(target_arch="x86_64")]
        if std::arch::is_x86_feature_detected!("avx2"){
            // SAFETY: the CPU feature was just checked.
            unsafe{fill_avx2(self,f,out)};
        }else{fill(self,f,out);}
        #[cfg(not(target_arch="x86_64"))]
        fill(self,f,out);
        if out.iter().flatten().flatten().any(|z|!z.re.is_finite() || !z.im.is_finite()){return Err(Error::NonFinite);}
        Ok(())
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    use crate::directional_response;
    #[test]
    fn turns_match_the_standard_library(){
        let mut worst=0f64;
        for k in -40_000..40_000{
            let x=k as f64*1.000_123_4e-3;
            let (s,c)=turns([x,-x,x/64.,x+0.125]);
            // Reference on the exactly reduced argument.
            let r=x-x.round();
            let (a,b)=(2.*PI*r).sin_cos();
            worst=worst.max((s[0]-a).abs()).max((c[0]-b).abs()).max((s[1]+s[0]).abs());
        }
        assert!(worst<4e-16,"{worst:e}");
        let (s,c)=turns([0.25,0.5,-0.25,0.]);
        assert_eq!((s,c),([1.,0.,-1.,0.],[0.,-1.,0.,1.]));
    }
    #[test]
    fn blocks_match_the_scalar_reference_on_any_cpu(){
        let unit=|a:f64,b:f64|[a.cos()*b.cos(),a.sin()*b.cos(),b.sin()];
        // Unsorted channels, one without terms in multiples of four, one
        // direction along an arm.
        let terms=(0..19).map(|i|PathTerm{channel:[2,0,1,0][i%4],signed_jacobian:if i%2==0 {1.}else{-1.},
            offset_s:8.3*(i/2) as f64,tau_s:8.3+0.01*i as f64,
            receiver_offset_m:[1e9*i as f64,-2e9,3e8],direction:unit(i as f64,0.1*i as f64)}).collect::<Vec<_>>();
        let sky=(0..7).map(|i|{
            let (a,b)=if i==3 {(5.,0.5)}else{(0.9*i as f64,0.3*i as f64-0.8)};
            let (k,u)=(unit(a,b),[-a.sin(),a.cos(),0.]);
            SkyNode{k,u,v:crate::cross(k,u),weight_sr:1.}
        }).collect::<Vec<_>>();
        let block=Block::new(&terms,&sky);
        for f in [0.,1e-5,0.003,0.0299,0.1,0.9]{
            let mut out=[Response::default();7];
            block.respond(f,&mut out).unwrap();
            let mut plain=[Response::default();7];
            fill(&block,f,&mut plain);
            let scale=PI*f*9.*19.;
            for (k,node) in sky.iter().enumerate(){
                let expected=directional_response(f,&terms,node).unwrap();
                for (x,(y,z)) in expected.iter().flatten().zip(out[k].iter().flatten().zip(plain[k].iter().flatten())){
                    assert!((x.re-y.re).abs()<=2e-15*scale && (x.im-y.im).abs()<=2e-15*scale);
                    assert_eq!((y.re.to_bits(),y.im.to_bits()),(z.re.to_bits(),z.im.to_bits()));
                }
            }
        }
    }
}
