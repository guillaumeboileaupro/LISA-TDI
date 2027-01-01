// SPDX-License-Identifier: GPL-3.0-only
//! Direct finite-window covariance from continuous secondary-noise modes.
//! The positive-frequency independent primitive weights are one-sided
//! integrated variances, not FFT coefficients nor PSD densities.
use crate::{Error,sky_kernel::turns,retarded::{DelayTable,Filter,Light,LinkResponse,visit_link_terms}};
pub use gw_rust::stationary_fourier::Geometry;
use gw_rust::stationary_fourier::{Limits,multichannel_coefficients};
use std::f64::consts::TAU;

pub use gw_rust::welch_statistics::Window;

const DRIVERS:usize=12;

#[derive(Clone,Copy)]
struct Term{index:usize,offset_s:f64,weight:f64}

// Same operations in the same order with or without AVX2, hence the same bits.
macro_rules! wide {
    ($name:ident, $avx2:ident, $body:ident, ($($arg:ident:$kind:ty),*)) => {
        #[cfg(target_arch="x86_64")]
        #[target_feature(enable="avx2")]
        fn $avx2($($arg:$kind),*){$body($($arg),*)}
        fn $name($($arg:$kind),*){
            #[cfg(target_arch="x86_64")]
            if std::arch::is_x86_feature_detected!("avx2"){
                // SAFETY: the CPU feature was just checked.
                unsafe{$avx2($($arg),*)};
                return;
            }
            $body($($arg),*)
        }
    };
}

/// row += sum over samples of weight times the sample's channels.
#[inline(always)]
fn weighted_rows_body(samples:&[f64],weights:&[f64],row:&mut [f64]){
    for (x,&a) in samples.chunks_exact(row.len()).zip(weights){
        for (v,x) in row.iter_mut().zip(x){*v+=a*x;}
    }
}
wide!(weighted_rows,weighted_rows_avx2,weighted_rows_body,(samples:&[f64],weights:&[f64],row:&mut [f64]));

/// line += Re(a conj(column)) summed over modes, from column `from` on.
#[inline(always)]
fn weighted_modes_body(a:&[f64],columns:&[f64],from:usize,line:&mut [f64]){
    let rows=from+line.len();
    for (x,y) in a.chunks_exact(2).zip(columns.chunks_exact(2*rows)){
        let (re,im)=y.split_at(rows);
        for ((v,re),im) in line.iter_mut().zip(&re[from..]).zip(&im[from..]){*v+=x[0]*re+x[1]*im;}
    }
}
wide!(weighted_modes,weighted_modes_avx2,weighted_modes_body,(a:&[f64],columns:&[f64],from:usize,line:&mut [f64]));

// (cos, sin) of 2 pi f (index cadence), reduced modulo one cycle before
// rounding: both product errors are recovered by fused multiply-add. The
// result keeps binary64 accuracy however late the sample is in the record.
fn reception_phasor(f:f64,index:f64,cadence_s:f64)->Result<(f64,f64),Error>{
    let t=index*cadence_s;let dt=index.mul_add(cadence_s,-t);
    let cycles=f*t;let rest=f.mul_add(t,-cycles)+f*dt;
    if !cycles.is_finite() || !rest.is_finite(){return Err(Error::NonFinite);}
    let (s,c)=(TAU*((cycles-cycles.round())+rest)).sin_cos();
    Ok((c,s))
}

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

/// Contiguous segment interval, independent of the global observation origin.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct SegmentRange{pub first:usize,pub count:usize}

// Fourier rows (row, segment sample) of the shared one-segment operator, read
// off its action on unit impulses in groups of IMPULSES samples.
const IMPULSES:usize=32;
fn impulse_bytes(g:&Geometry<'_>,q:usize)->Result<usize,Error>{
    let n=g.segment_samples;
    // Impulse samples, returned coefficients and the operator's own scratch.
    mul(sum(&[mul(n,IMPULSES)?,mul(2*IMPULSES,q)?,mul(q,n)?,n])?,8)
}
fn fourier_rows(g:&Geometry<'_>,q:usize)->Result<Vec<f64>,Error>{
    let n=g.segment_samples;
    let one=Geometry{segment_samples:n,overlap_samples:0,segment_count:1,
        window:g.window,detrend_mean:g.detrend_mean,bins:g.bins};
    let mut rows=zeros(mul(q,n)?)?;
    let mut x=zeros(mul(n,IMPULSES)?)?;
    for first in (0..n).step_by(IMPULSES){
        let used=IMPULSES.min(n-first);
        x.fill(0.);
        for c in 0..used{x[(first+c)*IMPULSES+c]=1.;}
        let a=multichannel_coefficients(&one,IMPULSES,&x,
            Limits{max_working_bytes:usize::MAX,max_terms:usize::MAX}).map_err(shared_error)?;
        for c in 0..used{for r in 0..q{rows[r*n+first+c]=a[c*q+r];}}
    }
    Ok(rows)
}

struct SideSpec<'a>{
    drivers:usize,
    geometry:Geometry<'a>,
    first_sample:usize,
    sample_count:usize,
    entries:usize,
    filtered:bool,
    harmonic:usize,
    shared:usize,
    projection:usize,
    rows:usize,
    q:usize,
}
impl<'a> SideSpec<'a>{
    fn new(g:&Geometry<'a>,range:SegmentRange,generation:usize,response:&LinkResponse)->Result<Self,Error>{
        let drivers=response.drivers;let virtuals=mul(6,drivers)?;
        if range.count==0 || add(range.first,range.count)?>g.segment_count{
            return Err(Error::InvalidInput);
        }
        let geometry=Geometry{segment_samples:g.segment_samples,overlap_samples:g.overlap_samples,
            segment_count:range.count,window:g.window,detrend_mean:g.detrend_mean,bins:g.bins};
        let d=geometry.dimensions().map_err(shared_error)?;
        let first_sample=mul(range.first,g.segment_samples-g.overlap_samples)?;
        let sample_count=d.used_samples;
        let entries=mul(sample_count,response.terms_per_sample(generation)?)?;
        let harmonic=mul(sample_count,virtuals)?;
        let coeff=mul(d.rows,virtuals)?;
        let basis=mul(d.rows_per_segment,g.segment_samples)?;
        let shared=sum(&[basis,virtuals,coeff])?;
        let projection=mul(coeff,g.segment_samples)?;
        Ok(Self{drivers,geometry,first_sample,sample_count,entries,filtered:response.filter.is_some(),harmonic,shared,projection,
                rows:mul(3,d.rows)?,q:d.rows_per_segment})
    }
    fn bytes(&self)->Result<usize,Error>{
        // Impulse scratch is freed before the harmonic buffers are used, but
        // is charged with them.
        let light=if self.filtered{std::mem::size_of::<Light>()}else{0};
        sum(&[mul(self.entries,std::mem::size_of::<Term>()+light)?,mul(add(self.harmonic,self.shared)?,8)?,
            impulse_bytes(&self.geometry,self.q)?])
    }
    fn per_mode(&self)->Result<usize,Error>{
        sum(&[mul(self.entries,if self.filtered{40}else{4})?,mul(self.harmonic,7)?,self.projection])
    }
    fn index(&self,r:usize,a:usize,part:usize)->usize{
        let seg=r/(3*self.q);let o=(r/self.q)%3;let k=r%self.q;
        seg*6*self.drivers*self.q+(2*(o*self.drivers+a)+part)*self.q+k
    }
}
struct Side<'a,'b>{
    spec:&'a SideSpec<'b>,
    cadence_s:f64,
    paths:Vec<Term>,
    /// What light of each path met before the filter; empty without filter.
    light:Vec<Light>,
    filter:Option<&'a Filter>,
    response:Vec<f64>,
    fourier:Vec<f64>,
}
impl<'a,'b> Side<'a,'b>{
    fn new(spec:&'a SideSpec<'b>,delays:&DelayTable<'_>,start_s:f64,cadence_s:f64,
           generation:usize,link:&'a LinkResponse)->Result<Self,Error>{
        let n=spec.drivers;
        let time=|i:usize|start_s+cadence_s*(spec.first_sample+i) as f64;
        if !time(0).is_finite() ||
           !(1..spec.sample_count).all(|i|time(i).is_finite() && time(i)>time(i-1)){
            return Err(Error::InvalidInput);
        }
        let mut visited=0;
        let mut lights=Vec::new();
        if spec.filtered{lights.try_reserve_exact(spec.entries).map_err(|_|Error::Allocation)?;}
        let mut paths=Vec::new();paths.try_reserve_exact(spec.entries).map_err(|_|Error::Allocation)?;
        visit_link_terms(delays,link,start_s,cadence_s,generation,spec.first_sample,spec.sample_count,
            |i,o,a,offset,weight,light|{
                if !offset.is_finite() || !weight.is_finite() || !light.doppler.is_finite() || !light.travel_s.is_finite(){return Err(Error::NonFinite);}
                visited+=1;
                let index=(i*3*n+o*n+a)*2;
                // Readouts, clock correction and drift often act on the same
                // primitive at one epoch: keep a single summed weight.
                let mut same=None;
                for k in (0..paths.len()).rev(){
                    let t:&Term=&paths[k];
                    if t.offset_s!=offset || (spec.filtered && lights[k]!=light){break;}
                    if t.index==index{same=Some(k);break;}
                }
                match same{
                    Some(k)=>paths[k].weight+=weight,
                    None=>{
                        paths.push(Term{index,offset_s:offset,weight});
                        if spec.filtered{lights.push(light);}
                    }
                }
                Ok(())
            })?;
        if visited!=spec.entries{return Err(Error::InvalidInput);}
        Ok(Self{spec,cadence_s,paths,light:lights,filter:link.filter.as_deref(),response:zeros(spec.harmonic)?,fourier:fourier_rows(&spec.geometry,spec.q)?})
    }
    fn project(&mut self,f:f64,aet:bool)->Result<Vec<f64>,Error>{
        let n=self.spec.drivers;
        self.response.fill(0.);
        // Consecutive terms mostly share one retarded epoch: take runs of
        // equal epochs, and the phases of four runs at a time.
        let gain=self.filter.map(|h|h.at(f));
        let shift=self.filter.map_or(0.,|h|h.shift_hz);
        let mut next=0;
        while next<self.paths.len(){
            let mut ends=[0;4];
            let mut cycles=[0.;4];
            let first=next;
            let mut runs=0;
            while runs<4 && next<self.paths.len(){
                let epoch=self.paths[next].offset_s;
                let light=self.light.get(next);
                cycles[runs]=-f*epoch;
                if let Some(light)=light{let c=shift*light.travel_s;cycles[runs]-=c-c.round();}
                // Beyond 2^50 turns the phase is meaningless.
                if cycles[runs].is_nan() || cycles[runs].abs()>1e15{return Err(Error::NonFinite);}
                while next<self.paths.len() && self.paths[next].offset_s==epoch && self.light.get(next)==light{next+=1;}
                ends[runs]=next;runs+=1;
            }
            let (sines,cosines)=turns(cycles);
            let mut from=first;
            for run in 0..runs{
                let (mut s,mut c)=(sines[run],cosines[run]);
                if let Some(gain)=&gain{
                    let (re,im)=gain.stretched(self.light[from].doppler)?;
                    (s,c)=(s*re+c*im,c*re-s*im);
                }
                for t in &self.paths[from..ends[run]]{
                    self.response[t.index]+=t.weight*c;
                    self.response[t.index+1]+=t.weight*s;
                }
                from=ends[run];
            }
        }
        // Paths cancel above on their own delays only. Adding the reception
        // phase to every path instead would leave uncancelled rounding that
        // grows with record time and dominates near TDI transfer nulls.
        // It refers to the GLOBAL first reception, common to all tiles.
        for (i,row) in self.response.chunks_exact_mut(6*n).enumerate(){
            let (c,s)=reception_phasor(f,(self.spec.first_sample+i) as f64,self.cadence_s)?;
            for z in row.chunks_exact_mut(2){
                (z[0],z[1])=(z[0]*c-z[1]*s,z[0]*s+z[1]*c);
            }
        }
        if aet{
            let (s6,s2,s3)=(6f64.sqrt(),2f64.sqrt(),3f64.sqrt());
            for row in self.response.chunks_exact_mut(6*n){
                for a in 0..2*n{
                    let (x,y,z)=(row[a],row[2*n+a],row[4*n+a]);
                    row[a]=(2.*x-y-z)/s6;
                    row[2*n+a]=(z-y)/s2;
                    row[4*n+a]=(x+y+z)/s3;
                }
            }
        }
        // Same sums in the same sample order as multichannel_coefficients,
        // but contiguous over channels and without rebuilding its operator.
        let (g,q,width)=(&self.spec.geometry,self.spec.q,6*n);
        let step=g.segment_samples-g.overlap_samples;
        let mut out=zeros(g.segment_count*q*width)?;
        let mut row=zeros(width)?;
        for (s,block) in out.chunks_exact_mut(q*width).enumerate(){
            let samples=&self.response[s*step*width..];
            for (r,a) in self.fourier.chunks_exact(g.segment_samples).enumerate(){
                row.fill(0.);
                weighted_rows(samples,a,&mut row);
                for (c,&v) in row.iter().enumerate(){block[c*q+r]=v;}
            }
        }
        if out.iter().any(|v|!v.is_finite()){return Err(Error::NonFinite);}
        Ok(out)
    }
}

/// Integrated positive-frequency driver measure. A factor is stored in
/// frequency, primitive driver, independent mode, real/imaginary order.
/// Its product B B^H is the integrated one-sided primitive CSD.
#[derive(Clone,Copy)]
pub enum Measure<'a>{
    /// Flat (frequency, primitive driver) integrated variances.
    Independent(&'a [f64]),
    Factor{rank:usize,values:&'a [f64]},
}
// Both sides' modes, the right side transposed, and one covariance line.
fn mode_buffers(l:usize,r:usize,symmetric:bool,modes:usize)->Result<usize,Error>{
    add(mul(mul(sum(&[l,if symmetric{0}else{r},r])?,modes)?,16)?,mul(r,8)?)
}

impl Measure<'_>{
    fn validate(&self,n:usize,drivers:usize)->Result<(),Error>{
        match self{
            Self::Independent(w) if w.len()==mul(n,drivers)? &&
                w.iter().all(|v|v.is_finite() && *v>=0.)=>Ok(()),
            Self::Factor{rank,values} if *rank>0 &&
                values.len()==mul(mul(mul(n,drivers)?,*rank)?,2)? &&
                values.iter().all(|v|v.is_finite())=>Ok(()),
            _=>Err(Error::InvalidInput),
        }
    }
    fn mode_bytes(&self,l:usize,r:usize,symmetric:bool,drivers:usize)->Result<usize,Error>{
        match self{
            Self::Independent(_)=>mode_buffers(l,r,symmetric,drivers),
            Self::Factor{rank,..}=>mode_buffers(l,r,symmetric,*rank),
        }
    }
    fn per_mode(&self,l:usize,r:usize,symmetric:bool,cells:usize,drivers:usize)->Result<usize,Error>{
        match self{
            Self::Independent(_)=>mul(cells,mul(drivers,2)?),
            Self::Factor{rank,..}=>{
                let rows=add(l,if symmetric{0}else{r})?;
                add(mul(mul(rows,*rank)?,mul(drivers,8)?)?,mul(cells,mul(*rank,4)?)?)
            }
        }
    }
}

// Contiguous (row, driver, re/im) responses scaled to unit-variance modes.
fn scaled(spec:&SideSpec<'_>,projected:&[f64],norm:&[f64],out:&mut [f64]){
    for (i,row) in out.chunks_exact_mut(2*norm.len()).enumerate(){
        for (a,(z,&scale)) in row.chunks_exact_mut(2).zip(norm).enumerate(){
            z[0]=projected[spec.index(i,a,0)]*scale;
            z[1]=projected[spec.index(i,a,1)]*scale;
        }
    }
}

// B is a caller-provided factor in fractional-frequency units; H is the
// complex retarded Fourier response to unit primitive modes. No CSD
// factorization, projection onto a PSD cone, or physical correlation model
// is performed by this geometry layer.
fn mix(spec:&SideSpec<'_>,projected:&[f64],factor:&[f64],rank:usize,
       out:&mut [f64]){
    for (i,row) in out.chunks_exact_mut(2*rank).enumerate(){
        for k in 0..rank{
            let(mut re,mut im)=(0.,0.);
            for a in 0..spec.drivers{
                let(hr,hi)=(projected[spec.index(i,a,0)],projected[spec.index(i,a,1)]);
                let j=2*(a*rank+k);
                let(br,bi)=(factor[j],factor[j+1]);
                re+=hr*br-hi*bi;
                im+=hr*bi+hi*br;
            }
            row[2*k]=re;row[2*k+1]=im;
        }
    }
}

/// Full dense covariance; exactly the same kernel as a tile covering all
/// segments. Preserves the existing ordering and accumulation arithmetic.
pub fn covariance(delays:&DelayTable<'_>,start_s:f64,cadence_s:f64,generation:usize,
    aet:bool,geometry:&Geometry<'_>,frequencies:&[f64],weights:&[[f64;DRIVERS]],
    max_working_bytes:usize,max_terms:usize)->Result<Vec<f64>,Error>{
    let all=SegmentRange{first:0,count:geometry.segment_count};
    covariance_block(delays,start_s,cadence_s,generation,aet,geometry,frequencies,weights,
                     all,all,max_working_bytes,max_terms)
}

/// Exact rectangular covariance between two contiguous segment ranges.
/// Only their reception samples and local Fourier coordinates are formed,
/// even if the ranges are far apart. No zeroing of off-diagonal blocks.
/// A tile can be produced independently and stored/processed externally.
/// The finite underlying mode measure and global observation must match.
pub fn covariance_block(delays:&DelayTable<'_>,start_s:f64,cadence_s:f64,generation:usize,
    aet:bool,geometry:&Geometry<'_>,frequencies:&[f64],weights:&[[f64;DRIVERS]],
    left:SegmentRange,right:SegmentRange,max_working_bytes:usize,max_terms:usize)
    ->Result<Vec<f64>,Error>{
    covariance_modes(delays,&LinkResponse::secondary(),start_s,cadence_s,generation,aet,geometry,frequencies,
        Measure::Independent(weights.as_flattened()),left,right,max_working_bytes,max_terms)
}

/// Exact covariance for a complex rectangular factor of the integrated CSD
/// at each frequency. Independent quadratures have unit variance. The rank
/// is the number of columns supplied (not an inferred numerical rank).
pub fn covariance_factor(delays:&DelayTable<'_>,start_s:f64,cadence_s:f64,generation:usize,
    aet:bool,geometry:&Geometry<'_>,frequencies:&[f64],rank:usize,factors:&[f64],
    max_working_bytes:usize,max_terms:usize)->Result<Vec<f64>,Error>{
    let all=SegmentRange{first:0,count:geometry.segment_count};
    covariance_factor_block(delays,start_s,cadence_s,generation,aet,geometry,frequencies,rank,
        factors,all,all,max_working_bytes,max_terms)
}

pub fn covariance_factor_block(delays:&DelayTable<'_>,start_s:f64,cadence_s:f64,generation:usize,
    aet:bool,geometry:&Geometry<'_>,frequencies:&[f64],rank:usize,factors:&[f64],
    left:SegmentRange,right:SegmentRange,max_working_bytes:usize,max_terms:usize)
    ->Result<Vec<f64>,Error>{
    covariance_modes(delays,&LinkResponse::secondary(),start_s,cadence_s,generation,aet,geometry,frequencies,
        Measure::Factor{rank,values:factors},left,right,max_working_bytes,max_terms)
}

/// Shared kernel for any finite linear link measurement model. The response
/// supplies the primitive topology; the measure must use its driver order.
pub fn covariance_modes(delays:&DelayTable<'_>,response:&LinkResponse,start_s:f64,cadence_s:f64,generation:usize,
    aet:bool,geometry:&Geometry<'_>,frequencies:&[f64],measure:Measure<'_>,
    left:SegmentRange,right:SegmentRange,max_working_bytes:usize,max_terms:usize)
    ->Result<Vec<f64>,Error>{
    let d=geometry.dimensions().map_err(shared_error)?;
    let count=d.used_samples;
    response.validate()?;
    let drivers=response.drivers;
    measure.validate(frequencies.len(),drivers)?;
    if !start_s.is_finite() || !cadence_s.is_finite() || cadence_s<=0. ||
       !matches!(generation,1|2) || frequencies.is_empty() ||
       !frequencies.iter().all(|&f|f.is_finite() && f>0. && f<=0.5/cadence_s) ||
       frequencies.windows(2).any(|p|p[0]>=p[1]) ||
        count as u128>(1u128<<53){
        return Err(Error::InvalidInput);
    }
    let last=start_s+cadence_s*(count-1) as f64;
    let previous=start_s+cadence_s*(count-2) as f64;
    if !last.is_finite() || last<=previous{return Err(Error::InvalidInput);}
    let l=SideSpec::new(geometry,left,generation,response)?;
    let symmetric=left==right;
    let r=if symmetric{None}else{Some(SideSpec::new(geometry,right,generation,response)?)};
    let rs=r.as_ref().unwrap_or(&l);
    let cells=mul(l.rows,rs.rows)?;
    // Budget all numeric scratch before allocation; the two side buffers
    // are absent for an identical diagonal interval.
    let bytes=sum(&[l.bytes()?,if let Some(spec)=&r{spec.bytes()?}else{0},
        mul(cells,16)?,mul(drivers,8)?,measure.mode_bytes(l.rows,rs.rows,symmetric,drivers)?])?;
    if bytes>max_working_bytes{return Err(Error::Allocation);}
    let prep=add(l.entries,if symmetric{0}else{rs.entries})?;
    let per_mode=sum(&[l.per_mode()?,if symmetric{0}else{rs.per_mode()?},measure.per_mode(l.rows,rs.rows,symmetric,cells,drivers)?])?;
    if add(prep,mul(frequencies.len(),per_mode)?)?>max_terms{return Err(Error::InvalidInput);}
    let mut ls=Side::new(&l,delays,start_s,cadence_s,generation,response)?;
    let mut right_side=match &r{Some(spec)=>Some(Side::new(spec,delays,start_s,cadence_s,generation,response)?),None=>None};
    let mut result=zeros(cells)?;
    let mut correction=zeros(cells)?;
    let mut norm=zeros(drivers)?;
    let modes=match measure{Measure::Independent(_)=>drivers,Measure::Factor{rank,..}=>rank};
    let mut mixed_l=zeros(mul(mul(l.rows,modes)?,2)?)?;
    let mut columns=zeros(mul(mul(rs.rows,modes)?,2)?)?;
    let mut line=zeros(rs.rows)?;
    let mut mixed_r=if symmetric{Vec::new()}else{zeros(mul(mul(rs.rows,modes)?,2)?)?};
    for (node,&f) in frequencies.iter().enumerate(){
        let lp=ls.project(f,aet)?;
        let rp=match &mut right_side{Some(side)=>Some(side.project(f,aet)?),None=>None};
        let rp=rp.as_ref().unwrap_or(&lp);
        match measure{
            Measure::Independent(w)=>{
                for (v,x) in norm.iter_mut().zip(&w[node*drivers..]){*v=x.sqrt();}
                scaled(&l,&lp,&norm,&mut mixed_l);
                if !symmetric{scaled(rs,rp,&norm,&mut mixed_r);}
            },
            Measure::Factor{rank,values}=>{
                let stride=2*drivers*rank;let factor=&values[node*stride..(node+1)*stride];
                mix(&l,&lp,factor,rank,&mut mixed_l);
                if !symmetric{mix(rs,rp,factor,rank,&mut mixed_r);}
            },
        }
        let mr=if symmetric{&mixed_l}else{&mixed_r};
        for (j,b) in mr.chunks_exact(2*modes).enumerate(){
            for (m,&x) in b.iter().enumerate(){columns[m*rs.rows+j]=x;}
        }
        // Row by row over all columns: the same sums over modes, in the same
        // order, as one cell at a time.
        for (i,a) in mixed_l.chunks_exact(2*modes).enumerate(){
            let from=if symmetric{i}else{0};
            let line=&mut line[from..];
            line.fill(0.);
            weighted_modes(a,&columns,from,line);
            let cells=i*rs.rows+from..(i+1)*rs.rows;
            for ((v,total),lost) in line.iter().zip(&mut result[cells.clone()]).zip(&mut correction[cells]){
                let x=v-*lost;let next=*total+x;
                *lost=(next-*total)-x;*total=next;
            }
        }
    }
    if symmetric{for i in 0..l.rows{for j in i+1..l.rows{result[j*l.rows+i]=result[i*l.rows+j];}}}
    if !result.iter().all(|x|x.is_finite()){return Err(Error::NonFinite);}
    Ok(result)
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn reception_phase_stays_accurate_late_in_the_record(){
        // f = 3/16 and cadence 1/4 are exact: the phase repeats every 64
        // samples at any distance. 0.1 and 0.3 are not, but their reduced
        // phase must still advance by one constant step.
        for k in 0..64{
            let a=reception_phasor(0.1875,k as f64,0.25).unwrap();
            let b=reception_phasor(0.1875,((1u64<<40)+k) as f64,0.25).unwrap();
            assert_eq!(a,b);
        }
        let (c1,s1)=reception_phasor(0.1,1.,0.3).unwrap();
        for k in [1e3,1e6,1e9]{
            let (c,s)=reception_phasor(0.1,k,0.3).unwrap();
            let (cn,sn)=reception_phasor(0.1,k+1.,0.3).unwrap();
            assert!((cn-(c*c1-s*s1)).abs()<2e-15 && (sn-(s*c1+c*s1)).abs()<2e-15);
        }
        assert!(reception_phasor(1e300,1e300,1.).is_err());
    }

    #[test]
    fn static_null_does_not_fill_with_record_time(){
        // Static unequal arms: a stationary response, so the same segment
        // covariance at any record time, including at the TDI-2 null.
        let t=[-1000.,4e8];let tau=[[8.2,8.2,8.3,8.3,8.4,8.4];2];let rate=[[0.;6];2];
        let delays=DelayTable::new(&t,&tau,&rate).unwrap();
        let g=Geometry{segment_samples:64,overlap_samples:0,segment_count:3_000_000,
            window:Window::PeriodicHann,detrend_mean:true,bins:&[8]};
        let at=|first|{let r=SegmentRange{first,count:1};
            covariance_block(&delays,0.,2.,2,true,&g,&[2./(4.*8.3)],&[[1.;12]],r,r,4_000_000,40_000_000).unwrap()};
        let (a,b)=(at(0),at(2_999_999));
        for c in 0..3{
            let power=|v:&[f64]|v[2*c*7]+v[(2*c+1)*7];
            assert!((power(&b)/power(&a)-1.).abs()<1e-10,"{c} {:e} {:e}",power(&a),power(&b));
        }
    }

    #[test]
    fn rectangular_tiles_match_dense_and_admit_distant_ranges(){
        let t=[-100.,50000.];let tau=[[8.1,8.2,8.3,8.4,8.5,8.6];2];let rate=[[0.;6];2];
        let delays=DelayTable::new(&t,&tau,&rate).unwrap();
        let g=Geometry{segment_samples:8,overlap_samples:4,segment_count:4,
            window:Window::PeriodicHann,detrend_mean:true,bins:&[1,3]};
        let f=[0.009,0.041,0.073];let w=[[1.;12];3];
        let full=covariance(&delays,80.,4.,2,true,&g,&f,&w,2_000_000,20_000_000).unwrap();
        let left=SegmentRange{first:1,count:2};let right=SegmentRange{first:0,count:3};
        let tile=covariance_block(&delays,80.,4.,2,true,&g,&f,&w,left,right,2_000_000,20_000_000).unwrap();
        for i in 0..24{for j in 0..36{
            assert_eq!(tile[i*36+j].to_bits(),full[(i+12)*48+j].to_bits());
        }}
        let long=Geometry{segment_count:1000,..g};
        let last=SegmentRange{first:998,count:2};
        assert_eq!(covariance(&delays,80.,4.,2,true,&long,&f,&w,200_000,20_000_000),
            Err(Error::Allocation));
        let far=covariance_block(&delays,80.,4.,2,true,&long,&f,&w,left,last,200_000,20_000_000).unwrap();
        assert_eq!(far.len(),24*24);
        assert!(far.iter().any(|&v|v!=0.));
    }

    #[test]
    fn complex_factor_limits_and_rectangular_tiles(){
        let t=[-100.,1000.];let tau=[[8.1,8.2,8.3,8.4,8.5,8.6];2];let rate=[[0.;6];2];
        let delays=DelayTable::new(&t,&tau,&rate).unwrap();
        let g=Geometry{segment_samples:8,overlap_samples:4,segment_count:2,
            window:Window::PeriodicHann,detrend_mean:true,bins:&[1,3]};
        let f=[0.009,0.041,0.073];
        // Real diagonal factor is the independent model with squared amplitudes.
        let mut diagonal=vec![0.;f.len()*DRIVERS*DRIVERS*2];
        for n in 0..f.len(){for a in 0..DRIVERS{
            diagonal[2*(n*DRIVERS*DRIVERS+a*DRIVERS+a)]=1.;
        }}
        let independent=covariance(&delays,80.,4.,2,true,&g,&f,&[[1.;12];3],2_000_000,20_000_000).unwrap();
        let factor=covariance_factor(&delays,80.,4.,2,true,&g,&f,DRIVERS,&diagonal,2_000_000,20_000_000).unwrap();
        assert_eq!(factor,independent);
        // Nontrivial imaginary phase and unequal amplitudes, rank one.
        let complex:Vec<f64>=(0..f.len()*DRIVERS*2).map(|i|(i%7) as f64/7.).collect();
        let c=covariance_factor(&delays,80.,4.,2,true,&g,&f,1,&complex,2_000_000,20_000_000).unwrap();
        let left=SegmentRange{first:0,count:1};let right=SegmentRange{first:1,count:1};
        let tile=covariance_factor_block(&delays,80.,4.,2,true,&g,&f,1,&complex,left,right,2_000_000,20_000_000).unwrap();
        for i in 0..12{for j in 0..12{assert_eq!(tile[i*12+j].to_bits(),c[i*24+j+12].to_bits());}}
        assert!(covariance_factor(&delays,80.,4.,2,true,&g,&f,0,&[],2_000_000,20_000_000).is_err());
        assert!(covariance_factor(&delays,80.,4.,2,true,&g,&f,1,&complex[..complex.len()-1],2_000_000,20_000_000).is_err());
        assert_eq!(covariance_factor(&delays,80.,4.,2,true,&g,&f,1,&complex,64,20_000_000),Err(Error::Allocation));
    }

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
