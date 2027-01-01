// SPDX-License-Identifier: GPL-3.0-only
//! Ranging noise multiplying laser noise, to first order in ranging noise.
//!
//! An error n(t) of the delay applied to x adds -d/dt [n(t) (D x)(t)]. The
//! spectrum of this product is a convolution over the laser frequency g. All
//! steps that use the same measured light time share the same error, so they
//! add coherently. Light times are constant. Same model as the Python module
//! ranging_noise.py; the signals entering each delay are found by a backward
//! recursion along the beam instead of explicit sums.
use crate::{Complex,Error};
use crate::retarded::{paths,LINKS};
use crate::split_carrier::Lock;
use std::f64::consts::TAU;
use std::thread;

#[derive(Clone,Copy)]
struct Step {row:usize,beam:usize,n:usize,sign:f64,before_s:f64}

/// Delay steps grouped by link, for one constellation and locking scheme.
pub struct RangingLaser {
    light_times_s:[f64;6],
    /// Free laser followed by each MOSA (named by the link it receives), with
    /// the delay of the copy.
    source:[(usize,f64);6],
    beams:Vec<(usize,Vec<usize>)>,
    steps:[Vec<Step>;6],
}

/// Laser products at consecutive nodes of the convolution.
pub struct Nodes {values:Vec<f64>,width:usize,ends:[usize;6]}

fn mul(a:Complex,b:Complex)->Complex{Complex{re:a.re*b.re-a.im*b.im,im:a.re*b.im+a.im*b.re}}
fn add(a:Complex,b:Complex)->Complex{Complex{re:a.re+b.re,im:a.im+b.im}}
fn conj(a:Complex)->Complex{Complex{re:a.re,im:-a.im}}
fn cis(turns:f64)->Complex{let (s,c)=(TAU*turns).sin_cos();Complex{re:c,im:s}}
/// MOSA on the same spacecraft, both named by the link they receive.
fn adjacent(link:usize)->usize{
    let (s,r)=LINKS[link];
    LINKS.iter().position(|&l|l==(6-s-r,r)).unwrap_or(link)
}
/// MOSAs 12, 23 and 31, whose laser remains in eta.
fn retained(link:usize)->bool{let (s,r)=LINKS[link];r%3+1==s}

fn split<T:Send>(items:&mut [T],size:usize,workers:usize,
        job:impl Fn(usize,&mut [T])->Result<(),Error>+Sync)->Result<(),Error>{
    let count=items.len()/size;
    if count==0{return Ok(());}
    let stride=count.div_ceil(workers.min(count));
    thread::scope(|scope|{
        let job=&job;
        let handles=items.chunks_mut(stride*size).enumerate()
            .map(|(k,chunk)|scope.spawn(move ||job(k*stride,chunk))).collect::<Vec<_>>();
        for h in handles{h.join().map_err(|_|Error::Worker)??;}
        Ok(())
    })
}

impl RangingLaser {
    /// Light times in LINKS order; locks in MOSA order 12,21,13,31,23,32.
    pub fn new(light_times_s:[f64;6],locks:[Lock;6],generation:usize)->Result<Self,Error>{
        if !light_times_s.iter().all(|t|t.is_finite() && *t>0.){return Err(Error::InvalidInput);}
        // MOSA ij receives link ji, its neighbour in LINKS.
        let mut source=[(0,0.);6];
        for (link,entry) in source.iter_mut().enumerate(){
            let (mut at,mut delay,mut hops)=(link,0.,0);
            loop{
                match locks[at^1]{
                    Lock::Cavity=>break,
                    Lock::Distant=>{delay+=light_times_s[at];at^=1;}
                    Lock::Adjacent=>at=adjacent(at),
                }
                hops+=1;
                if hops==6{return Err(Error::InvalidInput);}
            }
            *entry=(at,delay);
        }
        let mut out=Self{light_times_s,source,beams:Vec::new(),steps:Default::default()};
        for (row,pair) in paths(generation)?.iter().enumerate(){
            for (path,sign) in pair.iter().zip([1.,-1.]){
                let links=path[..4*generation].to_vec();
                let mut before_s=0.;
                for (n,&link) in links.iter().enumerate(){
                    out.steps[link].push(Step{row,beam:out.beams.len(),n,sign,before_s});
                    before_s+=light_times_s[link];
                }
                out.beams.push((row,links));
            }
        }
        Ok(out)
    }

    fn pairs(&self)->[usize;6]{
        let mut end=0;
        std::array::from_fn(|l|{let n=self.steps[l].len();end+=n*(n+1);end})
    }
    /// Numbers kept per output frequency while nodes are added.
    pub fn width(&self)->usize{self.pairs()[5]}

    /// laser_psd: one-sided spectra at |g| of each laser, in MOSA order.
    pub fn nodes(&self,frequencies:&[f64],laser_psd:&[[f64;6]],workers:usize)->Result<Nodes,Error>{
        if frequencies.len()!=laser_psd.len() || frequencies.is_empty() || workers==0 || workers>256
            || !frequencies.iter().all(|x|x.is_finite())
            || !laser_psd.iter().flatten().all(|x|x.is_finite() && *x>=0.){return Err(Error::InvalidInput);}
        let (ends,width)=(self.pairs(),self.width());
        let size=width.checked_mul(frequencies.len()).ok_or(Error::Allocation)?;
        let mut values=Vec::new();
        values.try_reserve_exact(size).map_err(|_|Error::Allocation)?;
        values.resize(size,0.);
        split(&mut values,width,workers,|first,chunk|{
            let mut entering=vec![[[Complex::default();6];8];self.beams.len()];
            for (k,out) in chunk.chunks_exact_mut(width).enumerate(){
                let g=frequencies[first+k];
                self.signals(g,&mut entering);
                let mut at=0;
                for steps in &self.steps{
                    for (i,p) in steps.iter().enumerate(){
                        for q in &steps[..=i]{
                            let mut sum=Complex::default();
                            for laser in 0..6{
                                let psd=laser_psd[first+k][laser^1];
                                let z=mul(entering[p.beam][p.n][laser],conj(entering[q.beam][q.n][laser]));
                                sum.re+=psd*z.re;sum.im+=psd*z.im;
                            }
                            out[at]=sum.re;out[at+1]=sum.im;at+=2;
                        }
                    }
                }
            }
            Ok(())
        })?;
        Ok(Nodes{values,width,ends})
    }

    /// Output of each delay of each beam, for unit noise of each free laser.
    fn signals(&self,g:f64,out:&mut [[[Complex;6];8]]){
        let delay:[Complex;6]=self.light_times_s.map(|t|cis(-g*t));
        let copy=self.source.map(|(_,t)|cis(-g*t));
        let plus=|y:&mut [Complex;6],mosa:usize,sign:f64|{
            let (z,c)=(&mut y[self.source[mosa].0],copy[mosa]);
            z.re+=sign*c.re;z.im+=sign*c.im;
        };
        for ((_,links),out) in self.beams.iter().zip(out){
            // Signal received from the rest of the beam.
            let mut rest=[Complex::default();6];
            for (n,&link) in links.iter().enumerate().rev(){
                // REF differences moved with the delay: laser of the sender.
                let mut entering=rest;
                if retained(link){
                    plus(&mut entering,adjacent(link^1),1.);
                    plus(&mut entering,link^1,-1.);
                }
                let delayed=entering.map(|z|mul(delay[link],z));
                out[n]=delayed;
                // SCI of this link plus the local REF part, and the beam so far.
                let mut carried=entering;
                plus(&mut carried,link^1,1.);
                rest=carried.map(|z|mul(delay[link],z));
                plus(&mut rest,if retained(link){link}else{adjacent(link)},-1.);
            }
        }
    }

    /// Add nodes to the sums of consecutive output frequencies. ranging_psd:
    /// one-sided spectra (output frequency, node, link) at |f-g|. Adding nodes
    /// in order gives the same bits for any split of nodes or frequencies.
    pub fn accumulate(&self,nodes:&Nodes,ranging_psd:&[[f64;6]],sums:&mut [f64],workers:usize)->Result<(),Error>{
        let count=nodes.values.len()/nodes.width;
        if nodes.width!=self.width() || !sums.len().is_multiple_of(nodes.width) || workers==0 || workers>256
            || ranging_psd.len()!=sums.len()/nodes.width*count
            || !ranging_psd.iter().flatten().all(|x|x.is_finite() && *x>=0.){return Err(Error::InvalidInput);}
        split(sums,nodes.width,workers,|first,chunk|{
            for (k,sums) in chunk.chunks_exact_mut(nodes.width).enumerate(){
                let noise=&ranging_psd[(first+k)*count..][..count];
                for (psd,values) in noise.iter().zip(nodes.values.chunks_exact(nodes.width)){
                    let mut start=0;
                    for (&p,&end) in psd.iter().zip(&nodes.ends){
                        if p!=0.{for (s,v) in sums[start..end].iter_mut().zip(&values[start..end]){*s+=p*v;}}
                        start=end;
                    }
                }
            }
            Ok(())
        })
    }

    /// One-sided XYZ cross-spectra from the sums over nodes of spacing step_hz.
    pub fn csd(&self,frequencies:&[f64],step_hz:f64,sums:&[f64])->Result<Vec<[[Complex;3];3]>,Error>{
        if sums.len()!=frequencies.len()*self.width(){return Err(Error::InvalidInput);}
        frequencies.iter().zip(sums.chunks_exact(self.width())).map(|(&f,sums)|{
            let mut out=[[Complex::default();3];3];
            let mut at=0;
            // Two-sided spectra are half the one-sided ones: 2 (1/2)(1/2).
            let scale=(TAU*f)*(TAU*f)*step_hz/2.;
            for steps in &self.steps{
                for (i,p) in steps.iter().enumerate(){
                    for (j,q) in steps[..=i].iter().enumerate(){
                        let mean=Complex{re:sums[at],im:sums[at+1]};at+=2;
                        let w=p.sign*q.sign*scale;
                        let phase=mul(cis(-f*p.before_s),conj(cis(-f*q.before_s)));
                        let z=mul(mean,phase);
                        let z=Complex{re:w*z.re,im:w*z.im};
                        if !z.re.is_finite() || !z.im.is_finite(){return Err(Error::NonFinite);}
                        out[p.row][q.row]=add(out[p.row][q.row],z);
                        if i!=j{out[q.row][p.row]=add(out[q.row][p.row],conj(z));}
                    }
                }
            }
            Ok(out)
        }).collect()
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    const T:[f64;6]=[8.1,8.2,8.3,8.4,8.5,8.6];

    #[test]
    fn splits_change_no_bit(){
        let model=RangingLaser::new(T,[Lock::Cavity;6],2).unwrap();
        let g=(0..50).map(|i|-1.+0.04*i as f64).collect::<Vec<_>>();
        let laser=g.iter().map(|x|std::array::from_fn(|i|1.+x*x*i as f64)).collect::<Vec<[f64;6]>>();
        let f=[0.01,0.03,0.2];
        let noise=f.iter().flat_map(|f|g.iter().map(move |g|std::array::from_fn(|i|1./(0.1+(f-g).abs()+i as f64))))
            .collect::<Vec<[f64;6]>>();
        let w=model.width();
        let mut whole=vec![0.;3*w];
        model.accumulate(&model.nodes(&g,&laser,1).unwrap(),&noise,&mut whole,1).unwrap();
        let mut parts=vec![0.;3*w];
        for (a,b) in [(0,17),(17,50)]{
            let nodes=model.nodes(&g[a..b],&laser[a..b],3).unwrap();
            let noise=(0..3).flat_map(|k|noise[50*k+a..50*k+b].to_vec()).collect::<Vec<_>>();
            model.accumulate(&nodes,&noise,&mut parts,2).unwrap();
        }
        assert!(whole.iter().zip(&parts).all(|(a,b)|a.to_bits()==b.to_bits()));
        let csd=model.csd(&f,0.04,&whole).unwrap();
        for m in &csd{for i in 0..3{
            assert!(m[i][i].re>0. && m[i][i].im.abs()<1e-12*m[i][i].re);
            for j in 0..3{assert!((m[i][j].re-m[j][i].re).abs()+(m[i][j].im+m[j][i].im).abs()<1e-12*m[i][i].re);}
        }}
    }

    #[test]
    fn invalid_input_and_closed_locks(){
        let free=[Lock::Cavity;6];
        assert!(RangingLaser::new([0.;6],free,2).is_err());
        assert!(RangingLaser::new(T,free,3).is_err());
        assert!(RangingLaser::new(T,[Lock::Distant;6],2).is_err());
        let model=RangingLaser::new(T,free,1).unwrap();
        assert!(model.nodes(&[0.1],&[[-1.;6]],1).is_err());
        let nodes=model.nodes(&[0.1],&[[1.;6]],1).unwrap();
        assert!(model.accumulate(&nodes,&[[1.;6];2],&mut vec![0.;model.width()],1).is_err());
    }
}
