// SPDX-License-Identifier: GPL-3.0-only
//! Independent latent sky-mode projection. No stochastic CSD factorization
//! and no substitution of a stationary transfer for moving time-domain data.
use crate::{directional_response, dot, unit, cross, Complex, Error, PathTerm, SkyNode, Sum, C_M_S};
use crate::orbit::Constellation;
use crate::retarded::paths;
use crate::broadband::{Frame, SampledStrain, ResponseRow};
use std::{f64::consts::PI, mem::size_of, thread};

const EMPTY_TERM: PathTerm = PathTerm {
    channel: 0, signed_jacobian: 0., offset_s: 0., tau_s: 0.,
    receiver_offset_m: [0.;3], direction: [0.;3],
};

fn path_terms(geometry: &Constellation, t: f64, generation: usize,
              output: &mut [PathTerm]) -> Result<(), Error> {
    let beams = paths(generation)?;
    if !t.is_finite() || output.len() != 24*generation { return Err(Error::InvalidInput); }
    let mut index = 0;
    for (channel, pair) in beams.iter().enumerate() {
        for (b, beam) in pair.iter().enumerate() {
            let sign = if b == 0 { 1. } else { -1. };
            let (mut offset, mut jac) = (0., 1.);
            for &link in beam.iter().take(4*generation) {
                let cone = geometry.light_cone(link, t-offset)?;
                output[index] = PathTerm {
                    channel, signed_jacobian: sign*jac, offset_s: offset,
                    tau_s: cone.tau_s, receiver_offset_m: cone.receiver_m,
                    direction: cone.direction,
                };
                index += 1;
                offset += cone.tau_s;
                jac *= 1.-cone.rate;
                if !offset.is_finite() || !jac.is_finite() { return Err(Error::NonFinite); }
            }
        }
    }
    if index != output.len() { return Err(Error::InvalidInput); }
    Ok(())
}

/// Retarded paths of one epoch, receivers relative to spacecraft 1 at that
/// epoch: the common phase this removes cancels in every covariance.
pub fn sky_terms(geometry: &Constellation, epoch: f64, generation: usize) -> Result<Vec<PathTerm>, Error> {
    if generation!=1 && generation!=2 { return Err(Error::InvalidInput); }
    let mut terms=vec![EMPTY_TERM;24*generation];
    path_terms(geometry,epoch,generation,&mut terms)?;
    let origin=geometry.state(0,epoch)?.0;
    for term in &mut terms {
        for (x,o) in term.receiver_offset_m.iter_mut().zip(origin) { *x-=o; }
    }
    Ok(terms)
}

fn checked_count(a: usize, b: usize, bytes: usize, budget: usize) -> Result<usize, Error> {
    let n=a.checked_mul(b).ok_or(Error::Allocation)?;
    if n.checked_mul(bytes).ok_or(Error::Allocation)? > budget { return Err(Error::Allocation); }
    Ok(n)
}

fn validate_sky(sky: &[SkyNode]) -> bool {
    !sky.is_empty() && sky.iter().all(|s| unit(s.k) && unit(s.u) && unit(s.v)
        && dot(s.u,s.v).abs() <= 1e-12 && dot(s.k,s.u).abs() <= 1e-12
        && dot(s.k,s.v).abs() <= 1e-12 && s.weight_sr.is_finite() && s.weight_sr>0.
        && cross(s.u,s.v).iter().zip(s.k).all(|(a,b)| (a-b).abs() <= 1e-12))
        && (sky.iter().map(|s| s.weight_sr).sum::<f64>()-4.*PI).abs()<=1e-10
}

fn workers_ok(workers:usize) -> bool { (1..=256).contains(&workers) }

/// Frozen retarded path transfer on the declared coordinate origin, for
/// independent already weighted strain Fourier coefficients. No sky weights
/// are applied here: those belong to the latent PSD construction.
pub struct FrozenSkyTransfer {
    frequency_count: usize,
    sky_count: usize,
    response: Vec<[[Complex;2];3]>,
}

impl FrozenSkyTransfer {
    pub fn new(geometry: &Constellation, epoch: f64, frequencies: &[f64],
               sky: &[SkyNode], generation: usize, workers: usize, max_transfer_bytes: usize)
        -> Result<Self,Error> {
        if !workers_ok(workers) || !(1..=2).contains(&generation)
            || frequencies.is_empty() || frequencies.iter().any(|f| !f.is_finite() || *f<0.)
            || frequencies.windows(2).any(|w| w[0]>=w[1]) || !validate_sky(sky) {
            return Err(Error::InvalidInput);
        }
        let count = checked_count(frequencies.len(),sky.len(),size_of::<[[Complex;2];3]>(),max_transfer_bytes)?;
        let mut terms=vec![EMPTY_TERM;24*generation];
        path_terms(geometry,epoch,generation,&mut terms)?;
        let mut response=Vec::new();
        response.try_reserve_exact(count).map_err(|_|Error::Allocation)?;
        response.resize(count,[[Complex::default();2];3]);
        let stride=frequencies.len().div_ceil(workers.min(frequencies.len()));
        let terms=&terms;
        thread::scope(|scope| {
            let mut jobs=Vec::new();
            for (fs, out) in frequencies.chunks(stride).zip(response.chunks_mut(stride*sky.len())) {
                jobs.push(scope.spawn(move || {
                    for (&f,row) in fs.iter().zip(out.chunks_mut(sky.len())) {
                        for (node,r) in sky.iter().zip(row) {
                            *r=directional_response(f,terms,node)?;
                        }
                    }
                    Ok::<(),Error>(())
                }));
            }
            for job in jobs {job.join().map_err(|_|Error::Worker)??;}
            Ok::<(),Error>(())
        })?;
        Ok(Self{frequency_count:frequencies.len(),sky_count:sky.len(),response})
    }

    pub fn frequencies(&self)->usize { self.frequency_count }
    pub fn sky_count(&self)->usize { self.sky_count }
    pub fn transfer_bytes(&self)->usize { self.response.len()*size_of::<[[Complex;2];3]>() }

    /// Input little-endian complex128 (frequency, direction, polarization)
    /// in the exact sky ordering. Output unnormalized rFFT coefficients
    /// (frequency, XYZ). Compensated sum and fixed order across workers.
    pub fn project(&self, coeff: &[u8], workers: usize) -> Result<Vec<[Complex;3]>,Error> {
        if !workers_ok(workers) {return Err(Error::InvalidInput);}
        let row_bytes=self.sky_count.checked_mul(32).ok_or(Error::Allocation)?;
        if coeff.len()!=self.frequency_count.checked_mul(row_bytes).ok_or(Error::Allocation)? {
            return Err(Error::InvalidInput);
        }
        let mut output=Vec::new();
        output.try_reserve_exact(self.frequency_count).map_err(|_|Error::Allocation)?;
        output.resize(self.frequency_count,[Complex::default();3]);
        let stride=self.frequency_count.div_ceil(workers.min(self.frequency_count));
        thread::scope(|scope| {
            let mut jobs=Vec::new();
            for ((input, resp), out) in coeff.chunks(stride*row_bytes)
                .zip(self.response.chunks(stride*self.sky_count)).zip(output.chunks_mut(stride)) {
                jobs.push(scope.spawn(move || {
                    for ((source,transfers),dest) in input.chunks_exact(row_bytes)
                        .zip(resp.chunks_exact(self.sky_count)).zip(out) {
                        let mut re=[Sum::default();3];
                        let mut im=[Sum::default();3];
                        for (mode,transfer) in source.chunks_exact(32).zip(transfers) {
                            for (p,z) in mode.chunks_exact(16).enumerate() {
                                let a=f64::from_le_bytes(z[..8].try_into().map_err(|_|Error::InvalidInput)?);
                                let b=f64::from_le_bytes(z[8..].try_into().map_err(|_|Error::InvalidInput)?);
                                if !a.is_finite() || !b.is_finite() {return Err(Error::InvalidInput);}
                                for i in 0..3 {
                                    let f=transfer[i][p];
                                    re[i].add(f.re*a-f.im*b);
                                    im[i].add(f.re*b+f.im*a);
                                }
                            }
                        }
                        for i in 0..3 {
                            dest[i]=Complex {re:re[i].value, im:im[i].value};
                            if !dest[i].re.is_finite() || !dest[i].im.is_finite() {
                                return Err(Error::NonFinite);
                            }
                        }
                    }
                    Ok::<(),Error>(())
                }));
            }
            for job in jobs {job.join().map_err(|_|Error::Worker)??;}
            Ok::<(),Error>(())
        })?;
        Ok(output)
    }
}

/// Native reusable moving-arm path geometry. One bounded observation segment
/// is cached, independently of sky directions and latent strain draws.
pub struct PreparedSkyPaths {
    times: Vec<f64>,
    terms: Vec<PathTerm>,
    terms_per_row: usize,
    support: (f64,f64),
}

impl PreparedSkyPaths {
    pub fn new(geometry: &Constellation, times: Vec<f64>, generation: usize, workers:usize,
               max_geometry_bytes:usize) -> Result<Self,Error> {
        if !workers_ok(workers) || !(1..=2).contains(&generation) || times.is_empty()
            || times.iter().any(|t|!t.is_finite()) || times.windows(2).any(|w|w[0]>=w[1]) {
            return Err(Error::InvalidInput);
        }
        let terms_per_row=24*generation;
        let time_bytes=times.len().checked_mul(size_of::<f64>()).ok_or(Error::Allocation)?;
        let budget=max_geometry_bytes.checked_sub(time_bytes).ok_or(Error::Allocation)?;
        let count=checked_count(times.len(),terms_per_row,size_of::<PathTerm>(),budget)?;
        let mut terms=Vec::new();
        terms.try_reserve_exact(count).map_err(|_|Error::Allocation)?;
        terms.resize(count,EMPTY_TERM);
        let stride=times.len().div_ceil(workers.min(times.len()));
        thread::scope(|scope| {
            let mut jobs=Vec::new();
            for (ts,out) in times.chunks(stride).zip(terms.chunks_mut(stride*terms_per_row)) {
                jobs.push(scope.spawn(move || {
                    for (&t,row) in ts.iter().zip(out.chunks_mut(terms_per_row)) {
                        path_terms(geometry,t,generation,row)?;
                    }
                    Ok::<(),Error>(())
                }));
            }
            for job in jobs {job.join().map_err(|_|Error::Worker)??;}
            Ok::<(),Error>(())
        })?;
        let (mut low,mut high)=(f64::INFINITY,f64::NEG_INFINITY);
        for (&t,row) in times.iter().zip(terms.chunks_exact(terms_per_row)) {
            for term in row {
                let q=t-term.offset_s;
                let travel=dot(term.receiver_offset_m,term.receiver_offset_m).sqrt()/C_M_S;
                low=low.min(q-travel-2.*term.tau_s);
                high=high.max(q+travel);
            }
        }
        if !low.is_finite() || !high.is_finite() {return Err(Error::NonFinite);}
        Ok(Self{times,terms,terms_per_row,support:(low,high)})
    }

    /// Conservative support covering all propagation directions and both
    /// endpoints of every retarded link secant, in coordinate seconds.
    pub fn support_bounds(&self)->(f64,f64) {self.support}
    pub fn geometry_bytes(&self)->usize {
        self.terms.len()*size_of::<PathTerm>()+self.times.len()*size_of::<f64>()
    }

    pub fn response(&self, strain:&SampledStrain, frame:Frame, workers:usize)
        -> Result<Vec<ResponseRow<3>>,Error> {
        if !workers_ok(workers) {return Err(Error::InvalidInput);}
        let mut output=Vec::new();
        output.try_reserve_exact(self.times.len()).map_err(|_|Error::Allocation)?;
        output.resize(self.times.len(),ResponseRow {values:[0.;3],valid:[true;3]});
        let stride=self.times.len().div_ceil(workers.min(self.times.len()));
        let n=self.terms_per_row;
        thread::scope(|scope| {
            let mut jobs=Vec::new();
            for ((times,terms),out) in self.times.chunks(stride)
                .zip(self.terms.chunks(stride*n)).zip(output.chunks_mut(stride)) {
                jobs.push(scope.spawn(move || {
                    for ((&t,row),dst) in times.iter().zip(terms.chunks_exact(n)).zip(out) {
                        for term in row {
                            let q=t-term.offset_s;
                            let (u,v,k)=frame.vectors();
                            let nu=dot(term.direction,u);
                            let nv=dot(term.direction,v);
                            let d=std::array::from_fn::<_,3,_>(|i|term.direction[i]-k[i]);
                            let delta=term.tau_s*dot(d,d)/2.;
                            let right=q-dot(term.receiver_offset_m,k)/C_M_S;
                            let i=term.channel;
                            if let Some(h)=strain.mean_derivative(right,delta)? {
                                let y=-term.tau_s/2.*((nu*nu-nv*nv)*h[0]+2.*nu*nv*h[1]);
                                dst.values[i]+=term.signed_jacobian*y;
                            } else {dst.valid[i]=false;}
                        }
                        for i in 0..3 {
                            if !dst.valid[i] {dst.values[i]=f64::NAN;}
                            else if !dst.values[i].is_finite() {return Err(Error::NonFinite);}
                        }
                    }
                    Ok::<(),Error>(())
                }));
            }
            for job in jobs {job.join().map_err(|_|Error::Worker)??;}
            Ok::<(),Error>(())
        })?;
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orbit::Orbit;
    use crate::broadband::xyz_response;

    fn triangle()->Constellation {
        let times=vec![-500.,-300.,300.,500.];
        let orbit=|p| Orbit::new(times.clone(),vec![p;4],vec![[0.;3];4]).unwrap();
        Constellation::new([orbit([0.;3]),orbit([8.*C_M_S,0.,0.]),orbit([4.*C_M_S,7.*C_M_S,0.])])
    }
    fn node()->SkyNode {SkyNode{k:[0.,0.,1.],u:[1.,0.,0.],v:[0.,1.,0.],weight_sr:4.*PI}}

    #[test]
    fn frozen_complex_projection_and_budget() {
        let g=triangle();
        let f=[0.,0.012,0.045];
        let sky=[node()];
        assert!(FrozenSkyTransfer::new(&g,0.,&f,&sky,2,1,1).is_err());
        let transfer=FrozenSkyTransfer::new(&g,0.,&f,&sky,2,1,300).unwrap();
        assert_eq!(transfer.transfer_bytes(),288);
        let mut bytes=Vec::new();
        for _ in f { for v in [1.2_f64,0.3,-0.5,0.7] { bytes.extend_from_slice(&v.to_le_bytes()); } }
        let one=transfer.project(&bytes,1).unwrap();
        let three=transfer.project(&bytes,3).unwrap();
        assert!(transfer.project(&bytes[..bytes.len()-1],1).is_err());
        assert_eq!(one[0][0].re,0.);
        for (a,b) in one.iter().flatten().zip(three.iter().flatten()) {
            assert_eq!(a.re.to_bits(),b.re.to_bits());
            assert_eq!(a.im.to_bits(),b.im.to_bits());
        }
        // At least one real response in the nonzero band.
        assert!(one[1].iter().any(|z|z.re!=0. || z.im!=0.));
    }

    #[test]
    fn prepared_moving_path_matches_direct_and_support() {
        let g=triangle();
        let times=vec![0.,3.2,10.,40.2];
        assert!(PreparedSkyPaths::new(&g,times.clone(),2,1,1).is_err());
        let prepared=PreparedSkyPaths::new(&g,times.clone(),2,3,20000).unwrap();
        let (lo,hi)=prepared.support_bounds();
        assert!(lo<0. && hi>40.);
        let h=(-200..201).map(|i|[(i as f64/31.).sin(),(i as f64/29.).cos()]).collect::<Vec<_>>();
        let strain=SampledStrain::new(&h,-200.,1.,None).unwrap();
        let frame=Frame::new([1.,0.,0.],[0.,1.,0.],[0.,0.,1.]).unwrap();
        let ref_y=xyz_response(&g,&strain,frame,&times,2,1).unwrap();
        let y=prepared.response(&strain,frame,3).unwrap();
        for (a,b) in y.iter().zip(ref_y) {
            assert_eq!(a.valid,b.valid);
            for (x,z) in a.values.iter().zip(b.values) { assert_eq!(x.to_bits(),z.to_bits()); }
        }
        let too_short=SampledStrain::new(&h[..4],0.,1.,None).unwrap();
        assert!(prepared.response(&too_short,frame,1).unwrap().iter().all(|r| !r.valid.iter().all(|v|*v)));
    }
}
