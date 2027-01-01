// SPDX-License-Identifier: GPL-3.0-only
//! Native CPU-parallel LISA response, retarded delay and geometric orbit kernels.
// No Python dependency, no FFT or global stationary approximation.
use std::f64::consts::PI;
use std::thread;

pub use gw_constants::C_M_S;

#[derive(Clone, Copy, Debug, Default)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct PathTerm {
    pub channel: usize,
    pub signed_jacobian: f64,
    pub offset_s: f64,
    pub tau_s: f64,
    pub receiver_offset_m: [f64; 3],
    pub direction: [f64; 3],
}

#[derive(Clone, Copy, Debug)]
pub struct SkyNode {
    pub k: [f64; 3],
    pub u: [f64; 3],
    pub v: [f64; 3],
    pub weight_sr: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidInput,
    Allocation,
    Worker,
    NonFinite,
    NotPositive,
    /// Samples of the record outside the window held in memory are needed.
    Window,
}

fn dot(a: [f64;3], b: [f64;3]) -> f64 {
    a.iter().zip(b).map(|(x,y)| x*y).sum()
}
fn cross(a: [f64;3], b: [f64;3]) -> [f64;3] {
    [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
}
fn finite(a: [f64;3]) -> bool { a.iter().all(|v| v.is_finite()) }
fn unit(a: [f64;3]) -> bool { finite(a) && (dot(a,a)-1.).abs()<1e-12 }
fn sinc(x: f64) -> f64 {
    if x == 0. { 1. } else { (PI*x).sin()/(PI*x) }
}

// Compensated summation over sky nodes, fixed order independent of worker count.
#[derive(Clone, Copy, Default)]
struct Sum { value: f64, correction:f64 }
impl Sum {
    fn add(&mut self, x: f64) {
        let v=x-self.correction;
        let next=self.value+v;
        self.correction=(next-self.value)-v;
        self.value=next;
    }
}

fn directional_response(f: f64, terms: &[PathTerm], sky_node: &SkyNode)
    -> Result<[[Complex; 2]; 3], Error> {
    let mut response = [[Complex::default(); 2]; 3];
    for term in terms {
        let nu=dot(term.direction,sky_node.u);
        let nv=dot(term.direction,sky_node.v);
        let d=std::array::from_fn::<_,3,_>(|i| term.direction[i]-sky_node.k[i]);
        let delta=term.tau_s*dot(d,d)/2.;
        let phase=-2.*PI*f*(term.offset_s+dot(term.receiver_offset_m,sky_node.k)/C_M_S+delta/2.);
        let (sin,cos)=phase.sin_cos();
        let amplitude=-PI*f*term.signed_jacobian*term.tau_s*sinc(f*delta);
        let pattern=[nu*nu-nv*nv,2.*nu*nv];
        for (p,value) in pattern.into_iter().enumerate() {
            response[term.channel][p].re += -amplitude*sin*value;
            response[term.channel][p].im += amplitude*cos*value;
        }
    }
    if response.iter().flatten().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(response)
}

// Frequencies of one worker. Directions are taken in blocks, in fixed order.
fn isotropic_chunk(frequencies:&[f64],terms:&[PathTerm],sky:&[SkyNode],out:&mut [[Complex;9]])
    -> Result<(), Error> {
    let mut sums=Vec::new();
    sums.try_reserve_exact(frequencies.len()).map_err(|_|Error::Allocation)?;
    sums.resize(frequencies.len(),[[Sum::default();2];9]);
    let mut responses=[sky_kernel::Response::default();sky_kernel::BLOCK];
    for nodes in sky.chunks(sky_kernel::BLOCK) {
        let block=sky_kernel::Block::new(terms,nodes);
        for (&f,total) in frequencies.iter().zip(&mut sums) {
            let responses=&mut responses[..nodes.len()];
            block.respond(f,responses)?;
            for (node,response) in nodes.iter().zip(responses) {
                let w=node.weight_sr/(8.*PI);
                for i in 0..3 {
                    for j in i..3 {
                        for (a,b) in response[i].iter().zip(&response[j]) {
                            total[3*i+j][0].add(w*(a.re*b.re+a.im*b.im));
                            total[3*i+j][1].add(w*(a.im*b.re-a.re*b.im));
                        }
                    }
                }
            }
        }
    }
    for (total,matrix) in sums.iter().zip(out) {*matrix=hermitian(total)?;}
    Ok(())
}

fn hermitian(total:&[[Sum;2];9])->Result<[Complex;9],Error> {
    let mut matrix=[Complex::default();9];
    for i in 0..3 {
        for j in i..3 {
            let re=total[3*i+j][0].value;
            let im=if i==j {0.} else {total[3*i+j][1].value};
            if !re.is_finite() || !im.is_finite() { return Err(Error::NonFinite); }
            matrix[3*i+j]=Complex {re,im};
            matrix[3*j+i]=Complex {re,im:-im};
        }
    }
    Ok(matrix)
}

/// Isotropic unpolarized response per total one-sided strain PSD.
/// Fixed summation order; memory O(frequency_count) excluding inputs.
/// Frequency slices are independent, with explicit bounded thread count.
pub fn isotropic_xyz(frequencies: &[f64], terms: &[PathTerm], sky: &[SkyNode],
                     workers: usize) -> Result<Vec<[Complex;9]>,Error> {
    if frequencies.is_empty() || terms.is_empty() || sky.is_empty()
        || workers==0 || workers>256
        || frequencies.iter().any(|f| !f.is_finite() || *f<0.)
        || terms.iter().any(|t| t.channel>=3 || !t.signed_jacobian.is_finite()
            || !t.offset_s.is_finite() || t.offset_s<0.
            || !t.tau_s.is_finite() || t.tau_s<=0.
            || !finite(t.receiver_offset_m) || !unit(t.direction))
        || sky.iter().any(|s| !unit(s.k) || !unit(s.u) || !unit(s.v)
            || dot(s.u,s.v).abs()>1e-12 || dot(s.k,s.u).abs()>1e-12
            || dot(s.k,s.v).abs()>1e-12 || !s.weight_sr.is_finite() || s.weight_sr<=0.
            || cross(s.u,s.v).iter().zip(s.k).any(|(x,y)| (x-y).abs()>1e-12))
        || (sky.iter().map(|s|s.weight_sr).sum::<f64>()-4.*PI).abs()>1e-10
    { return Err(Error::InvalidInput); }
    let mut output=Vec::new();
    output.try_reserve_exact(frequencies.len()).map_err(|_|Error::Allocation)?;
    output.resize(frequencies.len(),[Complex::default();9]);
    let chunk=frequencies.len().div_ceil(workers);
    thread::scope(|scope| {
        let mut handles=Vec::new();
        for (f,out) in frequencies.chunks(chunk).zip(output.chunks_mut(chunk)) {
            let handle=thread::Builder::new().spawn_scoped(scope,move || {
                isotropic_chunk(f,terms,sky,out)
            }).map_err(|_|Error::Worker)?;
            handles.push(handle);
        }
        for handle in handles { handle.join().map_err(|_|Error::Worker)??; }
        Ok::<(),Error>(())
    })?;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_link_analytic_and_worker_invariance() {
        let terms=[PathTerm {channel:0,signed_jacobian:1.,offset_s:0.,tau_s:8.,
            receiver_offset_m:[0.;3],direction:[1.,0.,0.]}];
        let sky=[SkyNode {k:[0.,0.,1.],u:[1.,0.,0.],v:[0.,1.,0.],weight_sr:4.*PI}];
        let f=[0.,0.01,0.023,0.07];
        let a=isotropic_xyz(&f,&terms,&sky,1).unwrap();
        let b=isotropic_xyz(&f,&terms,&sky,3).unwrap();
        for (i,&freq) in f.iter().enumerate() {
            let expected=(PI*freq*8.*sinc(freq*8.)).powi(2)/2.;
            assert!((a[i][0].re-expected).abs()<2e-15);
            for j in 0..9 {
                assert_eq!(a[i][j].re.to_bits(),b[i][j].re.to_bits());
                assert_eq!(a[i][j].im.to_bits(),b[i][j].im.to_bits());
            }
        }
        assert!(isotropic_xyz(&f,&terms,&sky,0).is_err());
    }
}

mod sky_kernel;
pub mod retarded;
pub mod sky_map;

pub mod orbit;
pub mod broadband;
pub mod velocity;
pub mod ranging_noise;
pub mod relativistic;

pub mod stochastic;

pub mod spectral_secondary;
pub mod block_band;
pub mod split_carrier;
