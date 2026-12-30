// SPDX-License-Identifier: GPL-3.0-only
use pyo3::prelude::*;
use pyo3::exceptions::{PyValueError,PyMemoryError};
use pyo3::types::PyBytes;
use lisa_tdi_kernels::{Error,retarded::{DelayTable,LinkResponse},split_carrier,
    spectral_secondary::{Geometry,Measure,Window,SegmentRange,covariance_modes}};

#[pyfunction]
pub fn secondary_mode_covariance<'py>(py:Python<'py>,times:Vec<f64>,delays:Vec<[f64;6]>,
    rates:Vec<[f64;6]>,start_s:f64,cadence_s:f64,generation:usize,aet:bool,
    segment_samples:usize,overlap_samples:usize,segment_count:usize,window:&str,
    detrend_mean:bool,bins:Vec<usize>,frequencies:Vec<f64>,weights:Vec<[f64;12]>,
    max_working_bytes:usize,max_terms:usize)->PyResult<Bound<'py,PyBytes>>{
    pack_covariance(py,times,delays,rates,start_s,cadence_s,generation,aet,
        segment_samples,overlap_samples,segment_count,window,detrend_mean,bins,frequencies,InputMeasure::Independent(weights.into_flattened()),LinkResponse::secondary(),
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
        segment_samples,overlap_samples,segment_count,window,detrend_mean,bins,frequencies,InputMeasure::Independent(weights.into_flattened()),LinkResponse::secondary(),
        Some((SegmentRange{first:left.0,count:left.1},SegmentRange{first:right.0,count:right.1})),
        max_working_bytes,max_terms)
}

enum InputMeasure{
    Independent(Vec<f64>),
    Factor{rank:usize,values:Vec<f64>},
}

/// Complex little-endian f64 pairs, shape (frequency, 12, rank, 2).
/// Empty block selects the full observation; otherwise exactly two ranges.
#[pyfunction]
pub fn secondary_factor_covariance<'py>(py:Python<'py>,times:Vec<f64>,delays:Vec<[f64;6]>,
    rates:Vec<[f64;6]>,start_s:f64,cadence_s:f64,generation:usize,aet:bool,
    segment_samples:usize,overlap_samples:usize,segment_count:usize,window:&str,
    detrend_mean:bool,bins:Vec<usize>,frequencies:Vec<f64>,rank:usize,factors:&[u8],
    ranges:Vec<(usize,usize)>,max_working_bytes:usize,max_terms:usize)
    ->PyResult<Bound<'py,PyBytes>>{
    if rank==0{return Err(PyValueError::new_err("factor rank must be positive"));}
    pack_bytes(py,times,delays,rates,start_s,cadence_s,generation,aet,segment_samples,
        overlap_samples,segment_count,window,detrend_mean,bins,frequencies,rank,factors,
        LinkResponse::secondary(),ranges,max_working_bytes,max_terms)
}

/// Split SCI/REF/TMI carriers through retarded xi/eta, 39 LISA-Noise
/// primitives. rank=0: real integrated weights (frequency, 39); otherwise
/// complex factor pairs (frequency, 39, rank, 2). Little-endian f64.
/// Fixed calibration: signed clock gains and 6 optical ratios. With 18 gains
/// and no modulation ratio, clocks are uncorrected (39 primitives). With 30
/// gains and 6 modulation ratios, sidebands correct them (57 primitives).
/// drift: 30 gain rates per second, reference time, and whether the
/// correction follows the drift.
#[pyfunction]
#[pyo3(signature=(times,delays,rates,start_s,cadence_s,generation,aet,segment_samples,overlap_samples,
    segment_count,window,detrend_mean,bins,frequencies,rank,measure,clock_gains,optical_ratios,
    modulation_ratios,ranges,max_working_bytes,max_terms,drift=None))]
pub fn split_carrier_covariance<'py>(py:Python<'py>,times:Vec<f64>,delays:Vec<[f64;6]>,
    rates:Vec<[f64;6]>,start_s:f64,cadence_s:f64,generation:usize,aet:bool,
    segment_samples:usize,overlap_samples:usize,segment_count:usize,window:&str,
    detrend_mean:bool,bins:Vec<usize>,frequencies:Vec<f64>,rank:usize,measure:&[u8],
    clock_gains:Vec<f64>,optical_ratios:[f64;6],modulation_ratios:Vec<f64>,
    ranges:Vec<(usize,usize)>,max_working_bytes:usize,max_terms:usize,
    drift:Option<(Vec<f64>,f64,bool)>)
    ->PyResult<Bound<'py,PyBytes>>{
    let response=eta(&clock_gains,&optical_ratios,&modulation_ratios,drift)?;
    pack_bytes(py,times,delays,rates,start_s,cadence_s,generation,aet,segment_samples,
        overlap_samples,segment_count,window,detrend_mean,bins,frequencies,rank,measure,
        response,ranges,max_working_bytes,max_terms)
}

fn eta(gains:&[f64],optical:&[f64;6],modulation:&[f64],drift:Option<(Vec<f64>,f64,bool)>)->PyResult<LinkResponse>{
    let shape=||PyValueError::new_err("expected 18 gains, or 30 gains with 6 modulation ratios");
    if modulation.is_empty(){
        if drift.is_some(){return Err(shape());}
        split_carrier::eta_response(gains.try_into().map_err(|_|shape())?,optical)
    }else{
        let gains=gains.try_into().map_err(|_|shape())?;
        let modulation=modulation.try_into().map_err(|_|shape())?;
        match drift{
            None=>split_carrier::clock_corrected_response(gains,optical,modulation),
            Some((rates,reference_s,tracked))=>split_carrier::drifting_response(gains,optical,modulation,
                rates.as_slice().try_into().map_err(|_|PyValueError::new_err("expected 30 gain rates"))?,
                reference_s,tracked),
        }
    }.map_err(|e|PyValueError::new_err(format!("native split carrier response: {e:?}")))
}

fn pack_bytes<'py>(py:Python<'py>,times:Vec<f64>,delays:Vec<[f64;6]>,
    rates:Vec<[f64;6]>,start_s:f64,cadence_s:f64,generation:usize,aet:bool,
    segment_samples:usize,overlap_samples:usize,segment_count:usize,window:&str,
    detrend_mean:bool,bins:Vec<usize>,frequencies:Vec<f64>,rank:usize,factors:&[u8],
    response:LinkResponse,ranges:Vec<(usize,usize)>,max_working_bytes:usize,max_terms:usize)
    ->PyResult<Bound<'py,PyBytes>>{
    let size=frequencies.len().checked_mul(response.drivers)
        .and_then(|v|v.checked_mul(if rank==0{8}else{rank.checked_mul(16)?})).ok_or_else(||PyMemoryError::new_err("factor size overflow"))?;
    if factors.len()!=size{return Err(PyValueError::new_err("invalid spectral measure byte length"));}
    let range=|r:(usize,usize)|SegmentRange{first:r.0,count:r.1};
    let block=match ranges.as_slice(){
        []=>None,[l,r]=>Some((range(*l),range(*r))),
        _=>return Err(PyValueError::new_err("expected zero or two segment ranges")),
    };
    // Include the Python byte input retained while the decoded numeric
    // values exist. Reject before allocating the decoded factor.
    let budget=max_working_bytes.checked_sub(size)
        .ok_or_else(||PyMemoryError::new_err("factor input budget exceeded"))?;
    let decoded=times.len().checked_mul(13).and_then(|v|v.checked_add(frequencies.len()))
        .and_then(|v|v.checked_add(bins.len())).and_then(|v|v.checked_mul(8))
        .and_then(|v|v.checked_add(size)).ok_or_else(||PyMemoryError::new_err("input size overflow"))?;
    if decoded>budget{return Err(PyMemoryError::new_err("decoded factor input budget exceeded"));}
    let mut values=Vec::new();
    values.try_reserve_exact(size/8).map_err(|_|PyMemoryError::new_err("factor allocation failed"))?;
    for chunk in factors.chunks_exact(8){values.push(f64::from_le_bytes(chunk.try_into().unwrap()));}
    pack_covariance(py,times,delays,rates,start_s,cadence_s,generation,aet,
        segment_samples,overlap_samples,segment_count,window,detrend_mean,bins,frequencies,
        if rank==0{InputMeasure::Independent(values)}else{InputMeasure::Factor{rank,values}},response,block,budget,max_terms)
}

fn pack_covariance<'py>(py:Python<'py>,times:Vec<f64>,delays:Vec<[f64;6]>,
    rates:Vec<[f64;6]>,start_s:f64,cadence_s:f64,generation:usize,aet:bool,
    segment_samples:usize,overlap_samples:usize,segment_count:usize,window:&str,
    detrend_mean:bool,bins:Vec<usize>,frequencies:Vec<f64>,measure:InputMeasure,response:LinkResponse,
    block:Option<(SegmentRange,SegmentRange)>,max_working_bytes:usize,max_terms:usize)
    ->PyResult<Bound<'py,PyBytes>>{
    let window=match window{"hann"=>Window::PeriodicHann,"boxcar"=>Window::Boxcar,
        _=>return Err(PyValueError::new_err("unknown Fourier window"))};
    // Charge decoded numeric inputs and simultaneous packed output.
    let measure_len=match &measure{
        InputMeasure::Independent(values)|InputMeasure::Factor{values,..}=>values.len(),
    };
    let bytes=times.len().checked_mul(13).and_then(|v|v.checked_add(frequencies.len()))
        .and_then(|v|v.checked_add(measure_len)).and_then(|v|v.checked_add(bins.len()))
        .and_then(|v|v.checked_mul(8)).ok_or_else(||PyMemoryError::new_err("input size overflow"))?;
    let budget=max_working_bytes.checked_sub(bytes)
        .ok_or_else(||PyMemoryError::new_err("numeric input budget exceeded"))?;
    let values=py.allow_threads(move ||{
        let table=DelayTable::new(&times,&delays,&rates)?;
        let g=Geometry{segment_samples,overlap_samples,segment_count,window,detrend_mean,bins:&bins};
        // The native calculation already charges two dense output matrices;
        // packing happens after its temporary buffers have been freed.
        let measure=match &measure{
            InputMeasure::Independent(w)=>Measure::Independent(w),
            InputMeasure::Factor{rank,values}=>Measure::Factor{rank:*rank,values},
        };
        let all=SegmentRange{first:0,count:segment_count};
        let (left,right)=block.unwrap_or((all,all));
        covariance_modes(&table,&response,start_s,cadence_s,generation,aet,&g,&frequencies,
            measure,left,right,budget,max_terms)
    }).map_err(|e|match e{Error::Allocation=>PyMemoryError::new_err("spectral covariance exceeds numeric byte budget"),
        _=>PyValueError::new_err(format!("native spectral covariance: {e:?}"))})?;
    PyBytes::new_with(py,values.len()*8,|buf|{
        for (dst,v) in buf.chunks_exact_mut(8).zip(values){dst.copy_from_slice(&v.to_le_bytes());}
        Ok(())
    })
}
