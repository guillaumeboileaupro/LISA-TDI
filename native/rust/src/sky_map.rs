// SPDX-License-Identifier: GPL-3.0-only
//! Time-local XYZ response to several polarized sky maps at once.
use crate::{cross, directional_response, dot, finite, unit, Complex, Error, PathTerm, SkyNode, Sum};
use std::thread;

/// Stokes I, Q, U, V per steradian of one pixel in one map.
pub type Stokes = [f64;4];

fn one_frequency(f: f64, terms: &[PathTerm], sky: &[SkyNode], maps: &[Stokes], out: &mut [[Complex;9]])
    -> Result<(), Error> {
    let count=out.len();
    let mut sums=Vec::new();
    sums.try_reserve_exact(count).map_err(|_|Error::Allocation)?;
    sums.resize(count,[[Sum::default();2];9]);
    for (n,node) in sky.iter().enumerate() {
        let r=directional_response(f,terms,node)?;
        for i in 0..3 {
            for j in i..3 {
                // z[p][q] = F_ip conj(F_jq)
                let z:[[Complex;2];2]=std::array::from_fn(|p|std::array::from_fn(|q|{
                    let (a,b)=(r[i][p],r[j][q]);
                    Complex {re:a.re*b.re+a.im*b.im,im:a.im*b.re-a.re*b.im}
                }));
                let (sum,diff)=((z[0][0].re+z[1][1].re,z[0][0].im+z[1][1].im),
                                (z[0][0].re-z[1][1].re,z[0][0].im-z[1][1].im));
                let (even,odd)=((z[0][1].re+z[1][0].re,z[0][1].im+z[1][0].im),
                                (z[0][1].re-z[1][0].re,z[0][1].im-z[1][0].im));
                for (m,total) in sums.iter_mut().enumerate() {
                    let [si,sq,su,sv]=maps[m*sky.len()+n];
                    let w=node.weight_sr/2.;
                    // Polarization matrix [[I+Q, U-iV], [U+iV, I-Q]]/2.
                    total[3*i+j][0].add(w*(si*sum.0+sq*diff.0+su*even.0+sv*odd.1));
                    total[3*i+j][1].add(w*(si*sum.1+sq*diff.1+su*even.1-sv*odd.0));
                }
            }
        }
    }
    for (total,matrix) in sums.iter().zip(out) {
        for i in 0..3 {
            for j in i..3 {
                let re=total[3*i+j][0].value;
                let im=if i==j {0.} else {total[3*i+j][1].value};
                if !re.is_finite() || !im.is_finite() {return Err(Error::NonFinite);}
                matrix[3*i+j]=Complex {re,im};
                matrix[3*j+i]=Complex {re,im:-im};
            }
        }
    }
    Ok(())
}

/// Integral of F P F^H over the sky, ordered (frequency, map). maps holds
/// Stokes values as (map, pixel); weight_sr is the solid angle of each pixel.
/// Signed maps are accepted. Fixed summation order whatever the worker count.
pub fn sky_maps_xyz(frequencies: &[f64], terms: &[PathTerm], sky: &[SkyNode], maps: &[Stokes],
                    workers: usize) -> Result<Vec<[Complex;9]>,Error> {
    if frequencies.is_empty() || terms.is_empty() || sky.is_empty() || maps.is_empty()
        || maps.len()%sky.len()!=0 || !(1..=256).contains(&workers)
        || frequencies.iter().any(|f|!f.is_finite() || *f<0.)
        || terms.iter().any(|t|t.channel>=3 || !t.signed_jacobian.is_finite()
            || !t.offset_s.is_finite() || t.offset_s<0. || !t.tau_s.is_finite() || t.tau_s<=0.
            || !finite(t.receiver_offset_m) || !unit(t.direction))
        || sky.iter().any(|s|!unit(s.k) || !unit(s.u) || !unit(s.v) || dot(s.u,s.v).abs()>1e-12
            || cross(s.u,s.v).iter().zip(s.k).any(|(x,y)|(x-y).abs()>1e-12)
            || !s.weight_sr.is_finite() || s.weight_sr<=0.)
        || maps.iter().flatten().any(|v|!v.is_finite()) {
        return Err(Error::InvalidInput);
    }
    let count=maps.len()/sky.len();
    let total=count.checked_mul(frequencies.len()).ok_or(Error::Allocation)?;
    let mut output=Vec::new();
    output.try_reserve_exact(total).map_err(|_|Error::Allocation)?;
    output.resize(total,[Complex::default();9]);
    let stride=frequencies.len().div_ceil(workers);
    thread::scope(|scope| {
        let mut jobs=Vec::new();
        for (fs,out) in frequencies.chunks(stride).zip(output.chunks_mut(stride*count)) {
            jobs.push(thread::Builder::new().spawn_scoped(scope,move || {
                for (&f,row) in fs.iter().zip(out.chunks_mut(count)) {
                    one_frequency(f,terms,sky,maps,row)?;
                }
                Ok::<(),Error>(())
            }).map_err(|_|Error::Worker)?);
        }
        for job in jobs {job.join().map_err(|_|Error::Worker)??;}
        Ok::<(),Error>(())
    })?;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isotropic_xyz;
    use std::f64::consts::PI;

    #[test]
    fn isotropic_limit_polarization_and_workers() {
        let term=|channel,direction|PathTerm {channel,signed_jacobian:1.,offset_s:0.,tau_s:8.,
            receiver_offset_m:[1e9,-2e9,3e8],direction};
        let terms=[term(0,[1.,0.,0.]),term(1,[0.6,0.8,0.])];
        let sky=[SkyNode {k:[0.,0.,1.],u:[1.,0.,0.],v:[0.,1.,0.],weight_sr:2.*PI},
                 SkyNode {k:[1.,0.,0.],u:[0.,1.,0.],v:[0.,0.,1.],weight_sr:2.*PI}];
        let f=[0.,0.01,0.023,0.07];
        let i=1./(4.*PI);
        let maps=[[i,0.,0.,0.],[i,0.,0.,0.],[i,i,0.,0.],[0.;4],[i,-i,0.,0.],[0.;4],[0.,0.,0.,i],[0.;4]];
        let one=sky_maps_xyz(&f,&terms,&sky,&maps,1).unwrap();
        let three=sky_maps_xyz(&f,&terms,&sky,&maps,3).unwrap();
        let iso=isotropic_xyz(&f,&terms,&sky,1).unwrap();
        for k in 0..f.len() {
            for j in 0..9 {
                assert!((one[4*k][j].re-iso[k][j].re).abs()<1e-15);
                assert!((one[4*k][j].im-iso[k][j].im).abs()<1e-15);
                for m in 0..4 {
                    assert_eq!(one[4*k+m][j].re.to_bits(),three[4*k+m][j].re.to_bits());
                    assert_eq!(one[4*k+m][j].im.to_bits(),three[4*k+m][j].im.to_bits());
                }
            }
            // A link along u sees only the plus polarization of the first pixel.
            assert_eq!(one[4*k+2][0].re,0.);
            assert_eq!(one[4*k+3][0].re,0.);
        }
        assert!(sky_maps_xyz(&f,&terms,&sky,&maps[..3],1).is_err());
        assert!(sky_maps_xyz(&f,&terms,&sky,&maps,0).is_err());
        assert!(sky_maps_xyz(&f,&terms,&sky,&[[f64::NAN;4];2],1).is_err());
    }
}
