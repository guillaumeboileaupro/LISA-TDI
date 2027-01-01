// SPDX-License-Identifier: GPL-3.0-only
use lisa_tdi_kernels::{isotropic_xyz,PathTerm,SkyNode};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyValueError,PyMemoryError};
use pyo3::types::PyBytes;
use pyo3::prelude::*;
mod broadband;
mod ranging_noise;
mod relativistic;
mod spectral_secondary;

type Term = (usize,f64,f64,f64,[f64;3],[f64;3]);
type Node = ([f64;3],[f64;3],[f64;3],f64);

#[pyfunction]
fn isotropic_covariance(py: Python<'_>, frequencies: Vec<f64>, terms: Vec<Term>,
                        sky: Vec<Node>, workers: usize) -> PyResult<Vec<(f64,f64)>> {
    let terms=terms.into_iter().map(|(channel,signed_jacobian,offset_s,tau_s,
                                      receiver_offset_m,direction)| PathTerm {
        channel,signed_jacobian,offset_s,tau_s,receiver_offset_m,direction
    }).collect::<Vec<_>>();
    let sky=sky.into_iter().map(|(k,u,v,weight_sr)|SkyNode {k,u,v,weight_sr})
        .collect::<Vec<_>>();
    let result=py.allow_threads(move || isotropic_xyz(&frequencies,&terms,&sky,workers))
        .map_err(|e|PyValueError::new_err(format!("native sky response: {e:?}")))?;
    Ok(result.into_iter().flatten().map(|z|(z.re,z.im)).collect())
}

/// Several Stokes maps at once. nodes: k, u, v and solid angle, 10 f64 per
/// pixel; maps: I, Q, U, V per pixel, one map after the other. Returns
/// complex128 bytes ordered (frequency, map, 3, 3).
#[pyfunction]
fn sky_maps_covariance<'py>(py:Python<'py>,frequencies:Vec<f64>,terms:Vec<Term>,nodes:&[u8],maps:&[u8],
                            workers:usize)->PyResult<Bound<'py,PyBytes>> {
    fn rows<const N:usize>(raw:&[u8])->PyResult<Vec<[f64;N]>> {
        if raw.is_empty() || raw.len()%(8*N)!=0 {return Err(PyValueError::new_err("invalid packed sky array"));}
        Ok(raw.chunks_exact(8*N).map(|row|std::array::from_fn(|i|{
            let mut b=[0u8;8];
            b.copy_from_slice(&row[8*i..8*i+8]);
            f64::from_le_bytes(b)
        })).collect())
    }
    let terms=terms.into_iter().map(|(channel,signed_jacobian,offset_s,tau_s,receiver_offset_m,direction)|
        PathTerm {channel,signed_jacobian,offset_s,tau_s,receiver_offset_m,direction}).collect::<Vec<_>>();
    let sky=rows::<10>(nodes)?.into_iter().map(|n|SkyNode {k:[n[0],n[1],n[2]],u:[n[3],n[4],n[5]],
        v:[n[6],n[7],n[8]],weight_sr:n[9]}).collect::<Vec<_>>();
    let maps=rows::<4>(maps)?;
    let result=py.allow_threads(||lisa_tdi_kernels::sky_map::sky_maps_xyz(&frequencies,&terms,&sky,&maps,workers))
        .map_err(|e|PyValueError::new_err(format!("native sky maps: {e:?}")))?;
    PyBytes::new_with(py,result.len()*144,|out|{
        for (dst,z) in out.chunks_exact_mut(16).zip(result.iter().flatten()) {
            dst[..8].copy_from_slice(&z.re.to_le_bytes());
            dst[8..].copy_from_slice(&z.im.to_le_bytes());
        }
        Ok(())
    })
}

#[pymodule]
fn lisa_tdi_native(module: &Bound<'_,PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(isotropic_covariance,module)?)?;
    module.add_function(wrap_pyfunction!(sky_maps_covariance,module)?)?;
    module.add_function(wrap_pyfunction!(sampled_michelson_block,module)?)?;
    module.add_function(wrap_pyfunction!(sampled_eta_block,module)?)?;
    module.add_function(wrap_pyfunction!(broadband::strain_response_block,module)?)?;
    module.add_function(wrap_pyfunction!(sampled_michelson_tap_plan,module)?)?;
    module.add_function(wrap_pyfunction!(sampled_secondary_tap_plan,module)?)?;
    module.add_function(wrap_pyfunction!(spectral_secondary::secondary_mode_covariance,module)?)?;
    module.add_function(wrap_pyfunction!(spectral_secondary::secondary_mode_covariance_block,module)?)?;
    module.add_function(wrap_pyfunction!(spectral_secondary::secondary_factor_covariance,module)?)?;
    module.add_function(wrap_pyfunction!(spectral_secondary::split_carrier_covariance,module)?)?;
    module.add_function(wrap_pyfunction!(spectral_secondary::covariance_band,module)?)?;
    module.add_function(wrap_pyfunction!(spectral_secondary::driver_paths,module)?)?;
    module.add_function(wrap_pyfunction!(spectral_secondary::band_cholesky,module)?)?;
    module.add_function(wrap_pyfunction!(spectral_secondary::band_gaussian_nll,module)?)?;
    module.add("SPLIT_CARRIER_PRIMITIVES",lisa_tdi_kernels::split_carrier::DRIVER_LABELS.to_vec())?;
    module.add("SPLIT_SIDEBAND_PRIMITIVES",lisa_tdi_kernels::split_carrier::sideband_driver_labels())?;
    module.add_class::<broadband::NativeConstellation>()?;
    module.add_class::<relativistic::NativeBodies>()?;
    module.add_class::<ranging_noise::NativeRangingLaser>()?;
    module.add_class::<relativistic::NativeClocks>()?;
    module.add_class::<broadband::NativeSampledStrain>()?;
    module.add_class::<broadband::NativeFrozenSkyTransfer>()?;
    module.add_class::<broadband::NativePreparedSkyPaths>()?;
    Ok(())
}

/// Delay table, grid and rows shared by the two block kernels below.
#[derive(FromPyObject)]
struct Block {
    times:Vec<f64>,delays:Vec<[f64;6]>,rates:Vec<[f64;6]>,
    start_s:f64,cadence_s:f64,generation:usize,fractional_frequency:bool,degree:usize,workers:usize,
    origin:usize,total:usize,first:usize,
}

fn run_block<const N:usize,const M:usize>(py:Python<'_>,samples:&Bound<'_,PyAny>,out:&Bound<'_,PyAny>,b:Block,
    kernel:impl Fn(lisa_tdi_kernels::retarded::Slab<'_,N>,&lisa_tdi_kernels::retarded::DelayTable<'_>,
        lisa_tdi_kernels::retarded::SampleGrid,usize,usize)->Result<Vec<[f64;M]>,lisa_tdi_kernels::Error>+Sync)
    ->PyResult<()>{
    use lisa_tdi_kernels::retarded::{DelayTable,Observable,SampleGrid,Slab};
    let (input,output)=(PyBuffer::<f64>::get(samples)?,PyBuffer::<f64>::get(out)?);
    if input.dimensions()!=2 || input.shape()[1]!=N || output.dimensions()!=2 || output.shape()[1]!=M {
        return Err(PyValueError::new_err("native sampled TDI: wrong array shape"));
    }
    let count=output.shape()[0];
    // The copy lets Rust run without the interpreter lock.
    let x=input.to_vec(py)?;
    let rows=py.allow_threads(||{
        let table=DelayTable::new(&b.times,&b.delays,&b.rates)?;
        let observable=if b.fractional_frequency {Observable::FractionalFrequency} else {Observable::Phase};
        kernel(Slab{values:x.as_chunks::<N>().0,origin:b.origin,total:b.total},&table,
            SampleGrid{start_s:b.start_s,cadence_s:b.cadence_s,generation:b.generation,observable,
                degree:b.degree,workers:b.workers},b.first,count)
    }).map_err(|e|PyValueError::new_err(format!("native sampled TDI: {e:?}")))?;
    output.copy_from_slice(py,rows.as_flattened())
}

/// Fill out (rows,3) with X/Y/Z of the six links in samples, a float64 slab.
#[pyfunction]
fn sampled_michelson_block(py:Python<'_>,samples:&Bound<'_,PyAny>,out:&Bound<'_,PyAny>,block:Block)->PyResult<()>{
    run_block::<6,3>(py,samples,out,block,lisa_tdi_kernels::retarded::michelson_block)
}

/// Fill out (rows,6) with the eta links of SCI, REF and TMI, 18 columns.
#[pyfunction]
fn sampled_eta_block(py:Python<'_>,samples:&Bound<'_,PyAny>,out:&Bound<'_,PyAny>,block:Block)->PyResult<()>{
    run_block::<18,6>(py,samples,out,block,lisa_tdi_kernels::retarded::eta_block)
}

#[pyfunction]
fn sampled_michelson_tap_plan<'py>(py:Python<'py>,times:Vec<f64>,
    delays:Vec<[f64;6]>,rates:Vec<[f64;6]>,start_s:f64,cadence_s:f64,count:usize,
    generation:usize,fractional_frequency:bool,aet:bool,degree:usize,max_working_bytes:usize,
    max_tap_terms:usize)->PyResult<(usize,usize,Bound<'py,PyBytes>)>{
    pack_tap_plan(py,times,delays,rates,start_s,cadence_s,count,generation,
        fractional_frequency,aet,degree,max_working_bytes,max_tap_terms,false)
}

#[pyfunction]
fn sampled_secondary_tap_plan<'py>(py:Python<'py>,times:Vec<f64>,
    delays:Vec<[f64;6]>,rates:Vec<[f64;6]>,start_s:f64,cadence_s:f64,count:usize,
    generation:usize,fractional_frequency:bool,aet:bool,degree:usize,max_working_bytes:usize,
    max_tap_terms:usize)->PyResult<(usize,usize,Bound<'py,PyBytes>)>{
    pack_tap_plan(py,times,delays,rates,start_s,cadence_s,count,generation,
        fractional_frequency,aet,degree,max_working_bytes,max_tap_terms,true)
}

fn pack_tap_plan<'py>(py:Python<'py>,times:Vec<f64>,delays:Vec<[f64;6]>,
    rates:Vec<[f64;6]>,start_s:f64,cadence_s:f64,count:usize,generation:usize,
    fractional_frequency:bool,aet:bool,degree:usize,max_working_bytes:usize,
    max_tap_terms:usize,secondary:bool)->PyResult<(usize,usize,Bound<'py,PyBytes>)>{
    use lisa_tdi_kernels::retarded::{DelayTable,SampleGrid,Observable,sampled_michelson_taps,sampled_secondary_taps};
    use lisa_tdi_kernels::Error;
    // Charge both the native output and the simultaneous immutable packed copy.
    let plan=py.allow_threads(move ||{
        let table=DelayTable::new(&times,&delays,&rates)?;
        let observable=if fractional_frequency{Observable::FractionalFrequency}else{Observable::Phase};
        let grid=SampleGrid{start_s,cadence_s,generation,observable,degree,workers:1};
        let mut plan=if secondary{sampled_secondary_taps(&table,grid,count,max_working_bytes/2,max_tap_terms)?}
            else{sampled_michelson_taps(&table,grid,count,max_working_bytes/2,max_tap_terms)?};
        if aet{plan.to_aet()?;}
        Ok::<_,Error>(plan)
    }).map_err(|e|match e{
        Error::Allocation=>PyMemoryError::new_err("native TDI tap plan exceeds allocation budget"),
        _=>PyValueError::new_err(format!("native TDI tap plan: {e:?}")),
    })?;
    let raw=PyBytes::new_with(py,plan.values.len()*8,|buf|{
        for (dst,v) in buf.chunks_exact_mut(8).zip(plan.values){dst.copy_from_slice(&v.to_le_bytes());}
        Ok(())
    })?;
    Ok((plan.prehistory,plan.lookahead,raw))
}
