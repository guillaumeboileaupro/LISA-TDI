// SPDX-License-Identifier: GPL-3.0-only
use pyo3::prelude::*;
use pyo3::exceptions::{PyValueError,PyMemoryError};
use pyo3::types::PyBytes;
use lisa_tdi_kernels::{Error,retarded::DelayTable,spectral_secondary::{Geometry,Window,SegmentRange,covariance,covariance_block}};

#[pyfunction]
pub fn secondary_mode_covariance<'py>(py:Python<'py>,times:Vec<f64>,delays:Vec<[f64;6]>,
    rates:Vec<[f64;6]>,start_s:f64,cadence_s:f64,generation:usize,aet:bool,
    segment_samples:usize,overlap_samples:usize,segment_count:usize,window:&str,
    detrend_mean:bool,bins:Vec<usize>,frequencies:Vec<f64>,weights:Vec<[f64;12]>,
    max_working_bytes:usize,max_terms:usize)->PyResult<Bound<'py,PyBytes>>{
    pack_covariance(py,times,delays,rates,start_s,cadence_s,generation,aet,
        segment_samples,overlap_samples,segment_count,window,detrend_mean,bins,frequencies,weights,
        None,max_working_bytes,max_terms)
}

#[pyfunction]
pub fn secondary_mode_covariance_block<'py>(py:Python<'py>,times:Vec<f64>,delays:Vec<[f64;6]>,
    rates:Vec<[f64;6]>,start_s:f64,cadence_s:f64,generation:usize,aet:bool,
    segment_samples:usize,overlap_samples:usize,segment_count:usize,window:&str,
    detrend_mean:bool,bins:Vec<usize>,frequencies:Vec<f64>,weights:Vec<[f64;12]>,
    left:(usize,usize),right:(usize,usize),max_working_bytes:usize,max_terms:usize)
    ->PyResult<Bound<'py,PyBytes>>{
    pack_covariance(py,times,delays,rates,start_s,cadence_s,generation,aet,
        segment_samples,overlap_samples,segment_count,window,detrend_mean,bins,frequencies,weights,
        Some((SegmentRange{first:left.0,count:left.1},SegmentRange{first:right.0,count:right.1})),
        max_working_bytes,max_terms)
}

fn pack_covariance<'py>(py:Python<'py>,times:Vec<f64>,delays:Vec<[f64;6]>,
    rates:Vec<[f64;6]>,start_s:f64,cadence_s:f64,generation:usize,aet:bool,
    segment_samples:usize,overlap_samples:usize,segment_count:usize,window:&str,
    detrend_mean:bool,bins:Vec<usize>,frequencies:Vec<f64>,weights:Vec<[f64;12]>,
    block:Option<(SegmentRange,SegmentRange)>,max_working_bytes:usize,max_terms:usize)
    ->PyResult<Bound<'py,PyBytes>>{
    let window=match window{"hann"=>Window::PeriodicHann,"boxcar"=>Window::Boxcar,
        _=>return Err(PyValueError::new_err("unknown Fourier window"))};
    // Charge decoded numeric inputs and simultaneous packed output.
    let bytes=times.len().checked_mul(13).and_then(|v|frequencies.len().checked_mul(13)
        .and_then(|w|v.checked_add(w))).and_then(|v|v.checked_add(bins.len()))
        .and_then(|v|v.checked_mul(8)).ok_or_else(||PyMemoryError::new_err("input size overflow"))?;
    let budget=max_working_bytes.checked_sub(bytes)
        .ok_or_else(||PyMemoryError::new_err("numeric input budget exceeded"))?;
    let values=py.allow_threads(move ||{
        let table=DelayTable::new(&times,&delays,&rates)?;
        let g=Geometry{segment_samples,overlap_samples,segment_count,window,detrend_mean,bins:&bins};
        // The native calculation already charges two dense output matrices;
        // packing happens after its temporary buffers have been freed.
        match block{
            Some((left,right))=>covariance_block(&table,start_s,cadence_s,generation,aet,&g,
                &frequencies,&weights,left,right,budget,max_terms),
            None=>covariance(&table,start_s,cadence_s,generation,aet,&g,&frequencies,&weights,budget,max_terms),
        }
    }).map_err(|e|match e{Error::Allocation=>PyMemoryError::new_err("spectral covariance exceeds numeric byte budget"),
        _=>PyValueError::new_err(format!("native spectral covariance: {e:?}"))})?;
    PyBytes::new_with(py,values.len()*8,|buf|{
        for (dst,v) in buf.chunks_exact_mut(8).zip(values){dst.copy_from_slice(&v.to_le_bytes());}
        Ok(())
    })
}
