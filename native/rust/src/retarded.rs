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
// q is relative to sample base, as in stencil(): the fractional part keeps the
// precision of the delay however long the record is. None: outside the record
// of total samples. get fails when the caller supplied too small a slab.
fn sample(total:usize,base:usize,q:f64,degree:usize,w:&[f64;32],get:impl Fn(usize)->Result<f64,Error>)
    ->Result<Option<f64>,Error>{
    if !q.is_finite() || q.abs()>total as f64 {return Ok(None);}
    let whole=q.floor();
    let Some(center)=base.checked_add_signed(whole as isize) else {return Ok(None)};
    let u=q-whole;
    if u==0. {return if center<total {get(center).map(Some)}else{Ok(None)};}
    let Some(start)=center.checked_sub(degree/2) else {return Ok(None)};
    if start+degree>=total{return Ok(None);}
    let scale=u.min(1.-u);
    let (mut numerator,mut denominator)=(0.,0.);
    for (k,&weight) in w.iter().take(degree+1).enumerate(){
        let term=weight*(scale/(u-(k as f64-(degree/2) as f64)));
        numerator+=term*get(start+k)?;
        denominator+=term;
    }
    Ok(Some(numerator/denominator))
}

/// Consecutive rows of a longer record: values holds rows origin.. of a
/// record of total samples. Validity always refers to the whole record.
#[derive(Clone,Copy,Debug)]
pub struct Slab<'a,const N:usize>{pub values:&'a [[f64;N]],pub origin:usize,pub total:usize}
impl<const N:usize> Slab<'_,N>{
    fn check(&self,grid:&SampleGrid,first:usize,count:usize)->Result<(),Error>{
        let end=self.origin.checked_add(self.values.len()).ok_or(Error::InvalidInput)?;
        let stop=first.checked_add(count).ok_or(Error::InvalidInput)?;
        let time=|i:usize|grid.start_s+grid.cadence_s*i as f64;
        if self.total<=grid.degree || end>self.total || count==0 || stop>self.total
            || !self.values.iter().flatten().all(|v|v.is_finite())
            || !grid.start_s.is_finite() || !grid.cadence_s.is_finite() || grid.cadence_s<=0.
            || grid.workers==0 || grid.workers>256
            || !(first..stop).all(|i|time(i).is_finite() && (i==0 || time(i)>time(i-1))){
            return Err(Error::InvalidInput);
        }
        Ok(())
    }
    fn row(&self,i:usize)->Result<&[f64;N],Error>{
        i.checked_sub(self.origin).and_then(|k|self.values.get(k)).ok_or(Error::InvalidInput)
    }
}

// Ordered rows first..first+count, in disjoint contiguous worker chunks.
pub(crate) fn parallel_rows<const N:usize>(first:usize,count:usize,workers:usize,
    row:impl Fn(usize)->Result<[f64;N],Error>+Sync)->Result<Vec<[f64;N]>,Error>{
    let chunk=count.div_ceil(workers.min(count));
    let mut out=Vec::new();
    out.try_reserve_exact(count).map_err(|_|Error::Allocation)?;
    out.resize(count,[f64::NAN;N]);
    thread::scope(|scope|{
        let jobs=out.chunks_mut(chunk).enumerate().map(|(c,part)|{
            let row=&row;
            scope.spawn(move ||->Result<(),Error>{
                for (k,slot) in part.iter_mut().enumerate(){*slot=row(first+c*chunk+k)?;}
                Ok(())
            })
        }).collect::<Vec<_>>();
        for job in jobs {job.join().map_err(|_|Error::Worker)??;}
        Ok::<_,Error>(())
    })?;
    Ok(out)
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
    let rows=michelson_block(Slab{values:x,origin:0,total:x.len()},delays,grid,0,x.len())?;
    Ok(rows.into_iter().map(|xyz|Row{xyz,valid:xyz.map(|v|!v.is_nan())}).collect())
}

/// Rows first..first+count of the same result, from a slab of the record.
/// Values do not depend on the split. NaN marks a channel without support in
/// the record; a slab shorter than the delays need is an error.
pub fn michelson_block(x:Slab<'_,6>,delays:&DelayTable<'_>,grid:SampleGrid,first:usize,count:usize)
    ->Result<Vec<[f64;3]>,Error>{
    let w=weights(grid.degree)?;
    let paths=paths(grid.generation)?;
    x.check(&grid,first,count)?;
    parallel_rows(first,count,grid.workers,|i|{
        let t=grid.start_s+grid.cadence_s*i as f64;
        let mut out=[0.;3];
        for (value,beams) in out.iter_mut().zip(&paths){
            let mut valid=true;
            for (b,beam) in beams.iter().enumerate(){
                let sign=if b==0 {1.}else{-1.};
                let (mut offset,mut jac)=(0.,1.);
                let len=4*grid.generation;
                for (k,&link) in beam.iter().take(len).enumerate(){
                    if let Some(v)=sample(x.total,i,-offset/grid.cadence_s,grid.degree,&w,|j|Ok(x.row(j)?[link]))?{
                        *value+=sign*if grid.observable==Observable::FractionalFrequency {jac*v}else{v};
                    }else{valid=false;}
                    // Even invalid samples must have consistent ephemeris support.
                    if k+1<len{
                        let (tau,rate)=delays.at(link,t-offset)?;
                        offset+=tau;
                        jac*=1.-rate;
                        if !offset.is_finite() || !jac.is_finite(){return Err(Error::NonFinite);}
                    }
                }
            }
            if !valid{*value=f64::NAN;}
            else if !value.is_finite(){return Err(Error::NonFinite);}
        }
        Ok(out)
    })
}

/// Six eta links, in LINKS order, from split carriers in fractional frequency.
/// Columns: SCI, REF then TMI, each in receiver-first MOSA order 12, 21, 13,
/// 31, 23, 32, which pairs MOSA column k with the link received there.
/// Delayed terms carry 1-d'. Same slab and NaN rules as michelson_block.
pub fn eta_block(x:Slab<'_,18>,delays:&DelayTable<'_>,grid:SampleGrid,first:usize,count:usize)
    ->Result<Vec<[f64;6]>,Error>{
    // Columns of the MOSA sharing the spacecraft of MOSA k.
    const ADJACENT:[usize;6]=[2,4,0,5,1,3];
    // MOSAs 12, 23 and 31 refer the remote laser to its neighbour.
    const CYCLIC:[bool;6]=[true,false,false,true,true,false];
    const REF:usize=6;
    const TMI:usize=12;
    let w=weights(grid.degree)?;
    if grid.observable!=Observable::FractionalFrequency{return Err(Error::InvalidInput);}
    x.check(&grid,first,count)?;
    parallel_rows(first,count,grid.workers,|i|{
        let t=grid.start_s+grid.cadence_s*i as f64;
        let here=x.row(i)?;
        let mut out=[f64::NAN;6];
        for (link,value) in out.iter_mut().enumerate(){
            // Link sr is received on MOSA rs; the remote MOSA is sr itself.
            let (m,far)=(link^1,link);
            let mut local=here[m]+(here[REF+m]-here[TMI+m])/2.;
            if !CYCLIC[m]{local+=(here[REF+ADJACENT[m]]-here[REF+m])/2.;}
            let (tau,rate)=delays.at(link,t)?;
            let remote=sample(x.total,i,-tau/grid.cadence_s,grid.degree,&w,|j|{
                let r=x.row(j)?;
                let v=(r[REF+far]-r[TMI+far])/2.;
                Ok(if CYCLIC[m]{v+(r[REF+far]-r[REF+ADJACENT[far]])/2.}else{v})
            })?;
            if let Some(v)=remote{
                *value=local+(1.-rate)*v;
                if !value.is_finite(){return Err(Error::NonFinite);}
            }
        }
        Ok(out)
    })
}

/// Bounded sampled response from the existing ordered TDI path polynomial.
/// Physical lag = encoded tap index - lookahead; input starts prehistory
/// samples before the unchanged reception grid.
pub struct TapPlan {
    pub prehistory:usize,
    pub lookahead:usize,
    pub values:Vec<f64>, // (reception sample, encoded tap, XYZ, latent)
    latent_channels:usize,
}

impl TapPlan {
    /// Apply the declared orthonormal A/E/T rows in-place, preserving
    /// the full directed link and tap order.
    pub fn to_aet(&mut self)->Result<(),Error>{
        let (s6,s2,s3)=(6f64.sqrt(),2f64.sqrt(),3f64.sqrt());
        let c=self.latent_channels;
        for rows in self.values.chunks_exact_mut(3*c){
            for a in 0..c{
                let (x,y,z)=(rows[a],rows[c+a],rows[2*c+a]);
                rows[a]=(2.*x-y-z)/s6;
                rows[c+a]=(z-y)/s2;
                rows[2*c+a]=(x+y+z)/s3;
            }
        }
        if self.values.iter().any(|v|!v.is_finite()){return Err(Error::NonFinite);}
        Ok(())
    }
}

// The final delayed sample is interpolated once, exactly as in sample().
// q is relative to the reception sample, keeping the fractional part
// independent of the number of preceding samples in the supplied record.
fn stencil(q:f64,degree:usize,w:&[f64;32],mut emit:impl FnMut(i64,f64)->Result<(),Error>)
    ->Result<(),Error>{
    if !q.is_finite() || q.abs()>((1u64<<52)-64) as f64{return Err(Error::InvalidInput);}
    let center=q.floor() as i64;
    let u=q-center as f64;
    if u==0.{return emit(-center,1.);}
    let start=center-(degree/2) as i64;
    let scale=u.min(1.-u);
    let mut terms=[0.;32];
    let mut denominator=0.;
    for k in 0..=degree{
        let term=w[k]*(scale/(u-(k as f64-(degree/2) as f64)));
        terms[k]=term;denominator+=term;
    }
    if !denominator.is_finite() || denominator==0.{return Err(Error::NonFinite);}
    for k in 0..=degree{
        let v=terms[k]/denominator;
        if !v.is_finite(){return Err(Error::NonFinite);}
        emit(-(start+k as i64),v)?;
    }
    Ok(())
}

/// Linear model of the measurement carried by each directed link, in LINKS
/// order. Local terms are evaluated at the link's reception time; delayed
/// terms follow that same link's own differentiated light time, including
/// its Doppler Jacobian. (primitive driver index, coefficient) pairs.
#[derive(Clone,Debug,PartialEq)]
pub struct LinkResponse{
    pub drivers:usize,
    pub local:[Vec<(usize,f64)>;6],
    pub delayed:[Vec<(usize,f64)>;6],
    pub telescope:Option<Box<Telescope>>,
    pub drift:Option<Box<Drift>>,
    pub ranging:Option<Box<Ranging>>,
    pub locking:Option<Box<Locking>>,
    pub filter:Option<Box<Filter>>,
}

/// Linear filter applied on board to every measurement, before any processing
/// delay: y(t) = sum of taps x(t - lag). Light received with Doppler factor s
/// crosses it at frequency s f, local noise at f. Delays vary linearly over
/// the filter length. Received light must be separate from processing delays.
/// With shift_hz, a multiple of the telemetry rate, a mode seen at f after
/// sampling had the frequency f + shift_hz on board. Processing delays then
/// act at f, but light time and filter at the true frequency. Time zero must
/// lie on the telemetry grid.
#[derive(Clone,Debug,PartialEq)]
pub struct Filter{pub taps:Vec<f64>,pub lags_s:Vec<f64>,pub shift_hz:f64}

/// Doppler factor and light time between emission and measurement.
#[derive(Clone,Copy,Debug,PartialEq)]
pub(crate) struct Light{pub doppler:f64,pub travel_s:f64}
const LOCAL:Light=Light{doppler:1.,travel_s:0.};

/// Terms of the gain expansion in s - 1; MAX_PHASE bounds its remainder below
/// binary64 rounding.
const GAIN_ORDER:usize=9;
const MAX_PHASE:f64=0.05;
pub(crate) struct FilterGain{coefficients:[(f64,f64);GAIN_ORDER],reach:f64}
impl Filter{
    pub(crate) fn at(&self,f:f64)->FilterGain{
        let f=f+self.shift_hz;
        let mut coefficients=[(0.,0.);GAIN_ORDER];
        let mut reach=0f64;
        for (&h,&lag) in self.taps.iter().zip(&self.lags_s){
            let x=std::f64::consts::TAU*f*lag;
            reach=reach.max(x.abs());
            let (s,c)=x.sin_cos();
            // h (-i x)^n / n! exp(-i x)
            let (mut re,mut im)=(h*c,-h*s);
            for (n,z) in coefficients.iter_mut().enumerate(){
                z.0+=re;z.1+=im;
                let k=x/(n+1) as f64;
                (re,im)=(im*k,-re*k);
            }
        }
        FilterGain{coefficients,reach}
    }
}
impl FilterGain{
    /// Gain at frequency stretch f.
    pub(crate) fn stretched(&self,stretch:f64)->Result<(f64,f64),Error>{
        let e=stretch-1.;
        if e==0.{return Ok(self.coefficients[0]);}
        if !((e*self.reach).abs()<=MAX_PHASE){return Err(Error::InvalidInput);}
        Ok(self.coefficients.iter().rev().fold((0.,0.),|a,z|(a.0*e+z.0,a.1*e+z.1)))
    }
}

/// Lasers locked on another beam. Drivers 0..6 are then lasers in MOSA order,
/// and a locked laser equals its source beam plus the listed local terms. Its
/// own driver remains, as the residual of an imperfect loop. Every laser term
/// is followed back to an unlocked laser, whatever delay led to it. Between
/// spacecraft the light takes the true light time, never the measured one.
#[derive(Clone,Debug,PartialEq)]
pub struct Locking{
    pub steps:[Option<LockStep>;6],
    /// Origin of the per-second drift terms.
    pub reference_s:f64,
}
#[derive(Clone,Debug,PartialEq)]
pub struct LockStep{
    pub source:usize,
    /// Directed link crossed by the source beam; None on one spacecraft.
    pub link:Option<usize>,
    pub local:Vec<(usize,f64)>,
    pub drift:Vec<(usize,f64)>,
}
impl Locking{
    /// Terms added behind one laser term; fails on a loop without a free laser.
    fn added(&self,mut laser:usize)->Result<usize,Error>{
        let mut n=0;
        for _ in 0..6{
            let Some(s)=self.steps.get(laser).and_then(|s|s.as_ref()) else{return Ok(n);};
            n+=s.local.len()+s.drift.len()+1;
            laser=s.source;
        }
        Err(Error::InvalidInput)
    }
}

/// Error of the delays used by the processing, per directed link: measured
/// minus true light time, bias + rate (t - reference_s) at reception time t.
/// Beam paths, processing-delayed terms and their Jacobians then follow the
/// measured delays. received and received_difference hold the light that
/// really crossed the link, for the link measurement and the telescoped
/// difference: they keep the true light time and Jacobian.
#[derive(Clone,Debug,PartialEq)]
pub struct Ranging{
    pub reference_s:f64,
    pub bias_s:[f64;6],
    pub rate:[f64;6],
    pub received:[Vec<(usize,f64)>;6],
    pub received_difference:[Vec<(usize,f64)>;6],
}

/// Linear drift of a telescoped response, per second from reference_s on the
/// delay table's time axis. Every rate acts at the retarded epoch where its
/// term is evaluated. coupling holds the rates known to the correction: the
/// true ones when it follows the measured beatnotes, zero when it is frozen.
#[derive(Clone,Debug,PartialEq)]
pub struct Drift{
    pub reference_s:f64,
    pub local:[Vec<(usize,f64)>;6],
    pub delayed:[Vec<(usize,f64)>;6],
    pub telescope:Telescope,
}

/// Correction of a spacecraft-common noise q by differential measurements.
/// difference (local, delayed) must measure D q_sender - q_receiver on each
/// link; coupling is the (receiver, sender) q coefficient of each link
/// measurement. Along one beam, with A_m the delay before step m,
/// A_k q_node(k) = q_node(0) + sum over m<k of A_m difference_m. Step m is
/// therefore weighted by minus the sum of all couplings after its receiver.
/// The leftover q_node(0) has equal total coupling in both Michelson beams
/// and cancels, for constant couplings, without assuming commuting delays.
#[derive(Clone,Debug,PartialEq)]
pub struct Telescope{
    pub coupling:[(f64,f64);6],
    pub local:[Vec<(usize,f64)>;6],
    pub delayed:[Vec<(usize,f64)>;6],
}

impl LinkResponse{
    fn links()->Self{
        Self{drivers:6,local:std::array::from_fn(|l|vec![(l,1.)]),
             delayed:std::array::from_fn(|_|Vec::new()),telescope:None,drift:None,ranging:None,locking:None,filter:None}
    }
    /// Reduced six OMS plus six TM drivers.
    pub fn secondary()->Self{
        Self{drivers:12,local:std::array::from_fn(|l|vec![(l,1.),(6+l,1.)]),
             delayed:std::array::from_fn(|l|vec![(6+REVERSE[l],1.)]),telescope:None,drift:None,ranging:None,locking:None,filter:None}
    }
    pub(crate) fn validate(&self)->Result<(),Error>{
        let telescopes=||self.telescope.iter().map(|t|&**t).chain(self.drift.iter().map(|d|&d.telescope));
        if self.drivers==0 || (self.drift.is_some() && self.telescope.is_none())
            || self.drift.iter().any(|d|!d.reference_s.is_finite())
            || self.ranging.iter().any(|r|!r.reference_s.is_finite()
                || r.bias_s.iter().chain(&r.rate).any(|v|!v.is_finite())
                || (self.telescope.is_none() && r.received_difference.iter().any(|v|!v.is_empty())))
            || self.local.iter().chain(&self.delayed)
                .chain(self.drift.iter().flat_map(|d|d.local.iter().chain(&d.delayed)))
                .chain(self.ranging.iter().flat_map(|r|r.received.iter().chain(&r.received_difference)))
                .chain(telescopes().flat_map(|t|t.local.iter().chain(&t.delayed)))
                .flatten().any(|&(a,c)|a>=self.drivers || !c.is_finite())
            || telescopes().flat_map(|t|&t.coupling).any(|c|!c.0.is_finite()||!c.1.is_finite()){
            return Err(Error::InvalidInput);
        }
        if let Some(h)=&self.filter{
            // Gain drift inside the filter window is not modelled.
            if self.ranging.is_none() || self.drift.is_some() || h.taps.is_empty()
                || h.taps.len()!=h.lags_s.len() || !h.shift_hz.is_finite()
                || h.taps.iter().chain(&h.lags_s).any(|v|!v.is_finite()){
                return Err(Error::InvalidInput);
            }
        }
        if let Some(k)=&self.locking{
            if self.drivers<6 || !k.reference_s.is_finite()
                || k.steps.iter().flatten().any(|s|s.source>=6 || s.link.is_some_and(|l|l>=6)
                    || s.local.iter().chain(&s.drift).any(|&(a,c)|a<6||a>=self.drivers||!c.is_finite())){
                return Err(Error::InvalidInput);
            }
            for laser in 0..6{k.added(laser)?;}
        }
        Ok(())
    }
    /// Exact number of retarded terms emitted per reception sample.
    pub(crate) fn terms_per_sample(&self,generation:usize)->Result<usize,Error>{
        let size=|v:&[(usize,f64)]|->Result<usize,Error>{
            let mut n=v.len();
            if let Some(k)=&self.locking{for &(a,_) in v{n+=k.added(a)?;}}
            Ok(n)
        };
        let mut counts=[0;6];
        for (l,n) in counts.iter_mut().enumerate(){
            *n=size(&self.local[l])?+size(&self.delayed[l])?;
            if let Some(t)=&self.telescope{*n+=size(&t.local[l])?+size(&t.delayed[l])?;}
            if let Some(d)=&self.drift{*n+=size(&d.local[l])?+size(&d.delayed[l])?
                +size(&d.telescope.local[l])?+size(&d.telescope.delayed[l])?;}
            if let Some(r)=&self.ranging{*n+=size(&r.received[l])?+size(&r.received_difference[l])?;}
        }
        Ok(paths(generation)?.iter().flatten().flat_map(|b|b.iter().take(4*generation))
            .map(|&l|counts[l]).sum())
    }
}

// Sender-receiver order is fixed by LINKS; opposite links share a test mass
// driver according to the reduced Hartwig et al. measurement convention.
pub(crate) const REVERSE: [usize;6] = [1,0,3,2,5,4];

// Shared continuous retarded paths. The sampled and spectral backends
// consume exactly the same ordered terms; only their final evaluation differs.
// Emitted values: sample, channel, driver, delay, weight, and what the light
// went through before it was measured.
fn visit_terms(delays:&DelayTable<'_>,grid:SampleGrid,first_sample:usize,count:usize,inputs:&LinkResponse,
               mut output:impl FnMut(usize,usize,usize,f64,f64,Light)->Result<(),Error>)
    ->Result<(),Error>{
    let paths=paths(grid.generation)?;
    let len=4*grid.generation;
    let time=|i:usize|->Result<f64,Error>{
        Ok(grid.start_s+grid.cadence_s*first_sample.checked_add(i).ok_or(Error::Allocation)? as f64)
    };
    // Each term, followed by the sources of a locked laser.
    let mut emit=|i:usize,channel:usize,mut a:usize,mut offset:f64,mut weight:f64,mut light:Light|->Result<(),Error>{
        output(i,channel,a,offset,weight,light)?;
        let Some(locking)=&inputs.locking else{return Ok(());};
        let t=time(i)?;
        while let Some(s)=locking.steps.get(a).and_then(|s|s.as_ref()){
            for &(b,c) in &s.local{output(i,channel,b,offset,weight*c,light)?;}
            let elapsed=t-offset-locking.reference_s;
            for &(b,c) in &s.drift{output(i,channel,b,offset,weight*elapsed*c,light)?;}
            if let Some(link)=s.link{
                let (tau,rate)=delays.at(link,t-offset)?;
                offset+=tau;light.doppler*=1.-rate;light.travel_s+=tau;
                if grid.observable==Observable::FractionalFrequency{weight*=1.-rate;}
            }
            a=s.source;
            output(i,channel,a,offset,weight,light)?;
        }
        Ok(())
    };
    // Delay known to the processing, and the true one.
    let measured=|link:usize,time:f64|->Result<((f64,f64),(f64,f64)),Error>{
        let (tau,rate)=delays.at(link,time)?;
        let Some(r)=&inputs.ranging else{return Ok(((tau,rate),(tau,rate)));};
        let used=(tau+(r.bias_s[link]+r.rate[link]*(time-r.reference_s)),rate+r.rate[link]);
        if !(used.0>0. && used.0.is_finite() && used.1<1.){return Err(Error::InvalidInput);}
        Ok((used,(tau,rate)))
    };
    for i in 0..count{
        let t=time(i)?;
        for (channel,beams) in paths.iter().enumerate(){
            for (beam_index,beam) in beams.iter().enumerate(){
                let sign=if beam_index==0{1.}else{-1.};
                let (mut offset,mut jac)=(0.,1.);
                // Coupling still ahead of each step: its sender, then every
                // later receiver and sender.
                let mut ahead=[0.;8];
                if let Some(c)=&inputs.telescope{
                    // Node epochs are only needed for drifting couplings.
                    let mut epoch=[0.;9];
                    if let Some(d)=&inputs.drift{
                        let mut offset=0.;
                        epoch[0]=t-d.reference_s;
                        for p in 0..len{
                            offset+=measured(beam[p],t-offset)?.0.0;
                            epoch[p+1]=t-offset-d.reference_s;
                        }
                    }
                    let rate=|l:usize|inputs.drift.as_ref().map_or((0.,0.),|d|d.telescope.coupling[l]);
                    let mut total=0.;
                    for p in (0..len).rev(){
                        let l=beam[p];
                        total+=c.coupling[l].1+rate(l).1*epoch[p+1];
                        ahead[p]=total;
                        total+=c.coupling[l].0+rate(l).0*epoch[p];
                    }
                }
                for (p,&link) in beam.iter().take(len).enumerate(){
                    let amplitude=if grid.observable==Observable::FractionalFrequency{sign*jac}else{sign};
                    for &(a,c) in &inputs.local[link]{emit(i,channel,a,offset,amplitude*c,LOCAL)?;}
                    if let Some(t)=&inputs.telescope{
                        for &(a,c) in &t.local[link]{emit(i,channel,a,offset,-amplitude*ahead[p]*c,LOCAL)?;}
                    }
                    if let Some(d)=&inputs.drift{
                        let elapsed=t-offset-d.reference_s;
                        for &(a,c) in &d.local[link]{emit(i,channel,a,offset,amplitude*elapsed*c,LOCAL)?;}
                        for &(a,c) in &d.telescope.local[link]{emit(i,channel,a,offset,-amplitude*ahead[p]*elapsed*c,LOCAL)?;}
                    }
                    if p+1<len || !inputs.delayed[link].is_empty() || inputs.telescope.is_some() || inputs.ranging.is_some(){
                        let ((tau,rate),(true_tau,true_rate))=measured(link,t-offset)?;
                        if let Some(r)=&inputs.ranging{
                            let received=Light{doppler:1.-true_rate,travel_s:true_tau};
                            let (offset,jac)=(offset+true_tau,jac*(1.-true_rate));
                            let amplitude=if grid.observable==Observable::FractionalFrequency{sign*jac}else{sign};
                            for &(a,c) in &r.received[link]{emit(i,channel,a,offset,amplitude*c,received)?;}
                            for &(a,c) in &r.received_difference[link]{emit(i,channel,a,offset,-amplitude*ahead[p]*c,received)?;}
                        }
                        offset+=tau;jac*=1.-rate;
                        if !offset.is_finite() || !jac.is_finite(){return Err(Error::NonFinite);}
                        let amplitude=if grid.observable==Observable::FractionalFrequency{sign*jac}else{sign};
                        for &(a,c) in &inputs.delayed[link]{emit(i,channel,a,offset,amplitude*c,LOCAL)?;}
                        if let Some(t)=&inputs.telescope{
                            for &(a,c) in &t.delayed[link]{emit(i,channel,a,offset,-amplitude*ahead[p]*c,LOCAL)?;}
                        }
                        if let Some(d)=&inputs.drift{
                            let elapsed=t-offset-d.reference_s;
                            for &(a,c) in &d.delayed[link]{emit(i,channel,a,offset,amplitude*elapsed*c,LOCAL)?;}
                            for &(a,c) in &d.telescope.delayed[link]{emit(i,channel,a,offset,-amplitude*ahead[p]*elapsed*c,LOCAL)?;}
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn visit_link_terms(delays:&DelayTable<'_>,response:&LinkResponse,start_s:f64,cadence_s:f64,
    generation:usize,first_sample:usize,count:usize,emit:impl FnMut(usize,usize,usize,f64,f64,Light)->Result<(),Error>)
    ->Result<(),Error>{
    let grid=SampleGrid{start_s,cadence_s,generation,observable:Observable::FractionalFrequency,
                        degree:3,workers:1};
    visit_terms(delays,grid,first_sample,count,response,emit)
}

/// One retarded term of a chosen driver, before any onboard filter.
pub struct DriverPath{
    pub sample:usize,pub channel:usize,
    /// Position in the requested driver list.
    pub driver:usize,
    pub delay_s:f64,pub weight:f64,
    /// Doppler factor of light before it was measured.
    pub doppler:f64,
}

/// XYZ paths of deterministic driver signals: each output sample is the sum of
/// weight times the driver at delay_s before reception. The response must have
/// no filter; a caller filtering the drivers applies its lags times doppler.
#[allow(clippy::too_many_arguments)]
pub fn driver_paths(delays:&DelayTable<'_>,response:&LinkResponse,start_s:f64,cadence_s:f64,
    generation:usize,count:usize,drivers:&[usize],max_paths:usize)->Result<Vec<DriverPath>,Error>{
    response.validate()?;
    if count==0 || !start_s.is_finite() || !cadence_s.is_finite() || cadence_s<=0. || response.filter.is_some()
        || !matches!(generation,1|2) || drivers.is_empty() || drivers.iter().any(|&a|a>=response.drivers){
        return Err(Error::InvalidInput);
    }
    let mut out=Vec::new();
    visit_link_terms(delays,response,start_s,cadence_s,generation,0,count,|sample,channel,a,delay_s,weight,light|{
        for (driver,_) in drivers.iter().enumerate().filter(|(_,&b)|b==a){
            if out.len()>=max_paths{return Err(Error::Allocation);}
            if !delay_s.is_finite() || !weight.is_finite(){return Err(Error::NonFinite);}
            out.try_reserve(1).map_err(|_|Error::Allocation)?;
            out.push(DriverPath{sample,channel,driver,delay_s,weight,doppler:light.doppler});
        }
        Ok(())
    })?;
    Ok(out)
}

fn visit_taps(delays:&DelayTable<'_>,grid:SampleGrid,count:usize,inputs:&LinkResponse,
              mut emit:impl FnMut(usize,usize,usize,i64,f64)->Result<(),Error>)
    ->Result<(),Error>{
    let w=weights(grid.degree)?;
    visit_terms(delays,grid,0,count,inputs,|i,o,a,offset,amplitude,_|{
        stencil(-offset/grid.cadence_s,grid.degree,&w,|lag,v|emit(i,o,a,lag,amplitude*v))
    })
}

/// Compile an explicit finite integer-grid representation of the existing
/// retarded Michelson sampled interpolation. Two passes discover physical
/// support, then accumulate weights; no padding or stationary assumption.
/// The serial plan is bounded before output allocation. max_tap_terms bounds
/// the number of stencil entries in both passes (not machine instructions).
pub fn sampled_michelson_taps(delays:&DelayTable<'_>,grid:SampleGrid,count:usize,
                             max_working_bytes:usize,max_tap_terms:usize)
    ->Result<TapPlan,Error>{
    compile_taps(delays,grid,count,&LinkResponse::links(),max_working_bytes,max_tap_terms)
}

/// Primitive secondary-noise projection for fractional-frequency TDI only.
/// These 12 stationary inputs are not the six mutually correlated,
/// generally nonstationary link measurements.
pub fn sampled_secondary_taps(delays:&DelayTable<'_>,grid:SampleGrid,count:usize,
                              max_working_bytes:usize,max_tap_terms:usize)
    ->Result<TapPlan,Error>{
    if grid.observable!=Observable::FractionalFrequency{return Err(Error::InvalidInput);}
    compile_taps(delays,grid,count,&LinkResponse::secondary(),max_working_bytes,max_tap_terms)
}

fn compile_taps(delays:&DelayTable<'_>,grid:SampleGrid,count:usize,inputs:&LinkResponse,
                max_working_bytes:usize,max_tap_terms:usize)->Result<TapPlan,Error>{
    weights(grid.degree)?;
    paths(grid.generation)?;
    if count==0 || !grid.start_s.is_finite() || !grid.cadence_s.is_finite()
        || grid.cadence_s<=0. || grid.workers!=1{
        return Err(Error::InvalidInput);
    }
    let entries=count.checked_mul(inputs.terms_per_sample(grid.generation)?)
        .and_then(|v|v.checked_mul(grid.degree+1)).and_then(|v|v.checked_mul(2))
        .ok_or(Error::Allocation)?;
    if entries>max_tap_terms{return Err(Error::InvalidInput);}
    let time=|i:usize|grid.start_s+grid.cadence_s*i as f64;
    if !(1..count).all(|i|time(i).is_finite() && time(i)>time(i-1)){
        return Err(Error::InvalidInput);
    }
    let (mut low,mut high)=(0i64,0i64);
    visit_taps(delays,grid,count,inputs,|_,_,_,lag,_|{
        low=low.min(lag);high=high.max(lag);Ok(())
    })?;
    let prehistory=usize::try_from(high).map_err(|_|Error::Allocation)?;
    let lookahead=usize::try_from(-low).map_err(|_|Error::Allocation)?;
    let taps=prehistory.checked_add(lookahead).and_then(|v|v.checked_add(1)).ok_or(Error::Allocation)?;
    let latent_channels=inputs.drivers;
    let cells=count.checked_mul(taps).and_then(|v|v.checked_mul(3*latent_channels)).ok_or(Error::Allocation)?;
    if cells.checked_mul(8).ok_or(Error::Allocation)?>max_working_bytes{return Err(Error::Allocation);}
    let mut values=Vec::new();
    values.try_reserve_exact(cells).map_err(|_|Error::Allocation)?;
    values.resize(cells,0.);
    visit_taps(delays,grid,count,inputs,|i,o,link,lag,v|{
        let tap=usize::try_from(lag-low).map_err(|_|Error::InvalidInput)?;
        if tap>=taps{return Err(Error::InvalidInput);}
        let index=((i*taps+tap)*3+o)*latent_channels+link;
        values[index]+=v;
        Ok(())
    })?;
    if values.iter().any(|v|!v.is_finite()){return Err(Error::NonFinite);}
    Ok(TapPlan{prehistory,lookahead,values,latent_channels})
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
        let at=|base,q|sample(x.len(),base,q,7,&w,|i|Ok(x[i][0])).unwrap();
        assert!(at(0,0.5).is_none() && at(2,-2.5).is_none() && at(31,1.).is_none());
        assert_eq!(at(20,-7.125),at(12,0.875));
        assert_eq!(at(0,31.),Some(31_f64.powi(3)));
        assert!((at(0,12.875).unwrap()/12.875_f64.powi(3)-1.).abs()<1e-14);
    }
    #[test]
    fn blocks_reproduce_the_whole_record(){
        let times=[-200.,2000.];
        let rates=[[1e-4,-2e-4,3e-4,0.,1e-4,-1e-4];2];
        let delays=times.map(|t:f64|std::array::from_fn(|j|8.+0.1*j as f64+t*rates[0][j]));
        let table=DelayTable::new(&times,&delays,&rates).unwrap();
        let grid=SampleGrid{start_s:3.,cadence_s:0.5,generation:2,
            observable:Observable::FractionalFrequency,degree:15,workers:3};
        let x=(0..700).map(|i|std::array::from_fn(|j|((i*(j+3)) as f64*0.07).sin())).collect::<Vec<[f64;18]>>();
        let all=Slab{values:&x,origin:0,total:700};
        let eta=eta_block(all,&table,grid,0,700).unwrap();
        let part=eta_block(Slab{values:&x[260..420],origin:260,total:700},&table,grid,301,97).unwrap();
        assert_eq!(part,eta[301..398]);
        assert!(eta[0].iter().all(|v|v.is_nan()) && eta[699].iter().all(|v|!v.is_nan()));
        assert!(eta_block(Slab{values:&x[300..420],origin:300,total:700},&table,grid,301,97).is_err());
        let y=x.iter().map(|r|std::array::from_fn(|j|r[j])).collect::<Vec<[f64;6]>>();
        let whole=michelson_block(Slab{values:&y,origin:0,total:700},&table,grid,0,700).unwrap();
        let part=michelson_block(Slab{values:&y[150..420],origin:150,total:700},&table,grid,301,97).unwrap();
        assert_eq!(part,whole[301..398]);
        assert!(michelson_block(Slab{values:&y,origin:1,total:700},&table,grid,0,10).is_err());
    }
    #[test]
    fn secondary_integer_grid_reuses_opposite_tm_driver(){
        let times=[-200.,1000.];
        let delays=[[8.;6];2];
        let rates=[[0.;6];2];
        let table=DelayTable::new(&times,&delays,&rates).unwrap();
        let grid=SampleGrid{start_s:80.,cadence_s:4.,generation:2,
            observable:Observable::FractionalFrequency,degree:15,workers:1};
        let count=3;
        let l=sampled_michelson_taps(&table,grid,count,1_000_000,1_000_000).unwrap();
        let p=sampled_secondary_taps(&table,grid,count,1_000_000,1_000_000).unwrap();
        assert_eq!(l.lookahead,0);
        assert_eq!(p.lookahead,0);
        assert_eq!(p.prehistory,l.prehistory+2);
        for t in 0..count{for d in 0..=p.prehistory{for o in 0..3{for a in 0..6{
            let get=|lag:usize,link:usize|if lag<=l.prehistory{
                l.values[((t*(l.prehistory+1)+lag)*3+o)*6+link]
            }else{0.};
            let base=((t*(p.prehistory+1)+d)*3+o)*12;
            assert_eq!(p.values[base+a],get(d,a));
            let reverse=if d>=2{get(d-2,REVERSE[a])}else{0.};
            assert_eq!(p.values[base+6+a],get(d,a)+reverse);
        }}}}
        let phase=SampleGrid{observable:Observable::Phase,..grid};
        assert!(sampled_secondary_taps(&table,phase,count,1_000_000,1_000_000).is_err());
    }
    #[test]
    fn tap_plan_matches_sampled_moving_paths(){
        let times=[-200.,1000.];
        let slope=[0.0001,0.0002,-0.0003,-0.0001,0.,0.0002];
        let a=[8.,8.1,8.4,8.3,8.2,8.5];
        let vals=times.map(|t|std::array::from_fn(|j|a[j]+t*slope[j]));
        let rates=[slope;2];
        let table=DelayTable::new(&times,&vals,&rates).unwrap();
        let grid=SampleGrid{start_s:80.,cadence_s:4.,generation:2,
            observable:Observable::FractionalFrequency,degree:15,workers:1};
        let count=16;
        let p=sampled_michelson_taps(&table,grid,count,8_000_000,1_000_000).unwrap();
        assert!(p.lookahead>0);
        let width=p.prehistory+p.lookahead+1;
        let length=count+width-1;
        let x=(0..length).map(|i|std::array::from_fn(|j|
            (i as f64*0.13+j as f64*0.19).sin())).collect::<Vec<[f64;6]>>();
        let reference=michelson_xyz(&x,&table,SampleGrid{
            start_s:grid.start_s-grid.cadence_s*p.prehistory as f64,..grid}).unwrap();
        for t in 0..count{
            let row=&reference[t+p.prehistory];
            assert!(row.valid.iter().all(|v|*v));
            for o in 0..3{
                let mut y=0.;
                for d in 0..width{for a in 0..6{
                    y+=p.values[((t*width+d)*3+o)*6+a]*x[t+width-1-d][a];
                }}
                assert!((y-row.xyz[o]).abs()<3e-13);
            }
        }
        assert!(matches!(sampled_michelson_taps(&table,grid,count,8,1_000_000),Err(Error::Allocation)));
        assert!(sampled_michelson_taps(&table,grid,count,8_000_000,1).is_err());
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
