// SPDX-License-Identifier: GPL-3.0-only
use pyo3::prelude::*;
use pyo3::exceptions::{PyValueError,PyMemoryError};
use pyo3::types::PyBytes;
use lisa_tdi_kernels::{Error,block_band::{self,Shape},retarded::{DelayTable,LinkResponse},split_carrier,
    spectral_secondary::{Geometry,Measure,Window,SegmentRange,covariance_modes}};

#[pyfunction]
pub fn secondary_mode_covariance<'py>(py:Python<'py>,times:Vec<f64>,delays:Vec<[f64;6]>,
    rates:Vec<[f64;6]>,start_s:f64,cadence_s:f64,generation:usize,aet:bool,
    segment_samples:usize,overlap_samples:usize,segment_count:usize,window:&str,
    detrend_mean:bool,bins:Vec<usize>,frequencies:Vec<f64>,weights:Vec<[f64;12]>,
    max_working_bytes:usize,max_terms:usize)->PyResult<Bound<'py,PyBytes>>{
    pack_covariance(py,times,delays,rates,start_s,cadence_s,generation,aet,
        segment_samples,overlap_samples,segment_count,window,detrend_mean,bins,frequencies,InputMeasure::Independent(weights.into_flattened()),LinkResponse::secondary(),
        Selection::All,max_working_bytes,max_terms)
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
        Selection::Tile(SegmentRange{first:left.0,count:left.1},SegmentRange{first:right.0,count:right.1}),
        max_working_bytes,max_terms)
}

/// Which covariance cells to return: the dense matrix, one rectangular tile,
/// or the block band of block_band::covariance.
#[derive(Clone,Copy)]
enum Selection{
    All,
    Tile(SegmentRange,SegmentRange),
    Band{bandwidth:usize,workers:usize},
}
fn selection(ranges:&[(usize,usize)])->PyResult<Selection>{
    let range=|r:(usize,usize)|SegmentRange{first:r.0,count:r.1};
    match ranges{
        []=>Ok(Selection::All),[l,r]=>Ok(Selection::Tile(range(*l),range(*r))),
        _=>Err(PyValueError::new_err("expected zero or two segment ranges")),
    }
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
        LinkResponse::secondary(),selection(&ranges)?,max_working_bytes,max_terms)
}

/// Split SCI/REF/TMI carriers through retarded xi/eta, 39 LISA-Noise
/// primitives. rank=0: real integrated weights (frequency, 39); otherwise
/// complex factor pairs (frequency, 39, rank, 2). Little-endian f64.
/// Fixed calibration: signed clock gains and 6 optical ratios. With 18 gains
/// and no modulation ratio, clocks are uncorrected (39 primitives). With 30
/// gains and 6 modulation ratios, sidebands correct them (57 primitives).
/// drift: 30 gain rates per second, reference time, and whether the
/// correction follows the drift. ranging: measured minus true delay of each
/// directed link, as biases (s), rates and their reference time. locking:
/// 0 cavity, 1 distant or 2 adjacent beam, for each laser in MOSA order.
/// filter: coefficients and lags (s) applied to every measurement, and the
/// frequency removed by sampling (Hz), 0 in band.
#[pyfunction]
#[pyo3(signature=(times,delays,rates,start_s,cadence_s,generation,aet,segment_samples,overlap_samples,
    segment_count,window,detrend_mean,bins,frequencies,rank,measure,clock_gains,optical_ratios,
    modulation_ratios,ranges,max_working_bytes,max_terms,drift=None,ranging=None,locking=None,filter=None))]
pub fn split_carrier_covariance<'py>(py:Python<'py>,times:Vec<f64>,delays:Vec<[f64;6]>,
    rates:Vec<[f64;6]>,start_s:f64,cadence_s:f64,generation:usize,aet:bool,
    segment_samples:usize,overlap_samples:usize,segment_count:usize,window:&str,
    detrend_mean:bool,bins:Vec<usize>,frequencies:Vec<f64>,rank:usize,measure:&[u8],
    clock_gains:Vec<f64>,optical_ratios:[f64;6],modulation_ratios:Vec<f64>,
    ranges:Vec<(usize,usize)>,max_working_bytes:usize,max_terms:usize,
    drift:Option<(Vec<f64>,f64,bool)>,ranging:Option<([f64;6],[f64;6],f64)>,locking:Option<[u8;6]>,filter:Option<(Vec<f64>,Vec<f64>,f64)>)
    ->PyResult<Bound<'py,PyBytes>>{
    let response=eta(&clock_gains,&optical_ratios,&modulation_ratios,drift,ranging,locking,filter)?;
    pack_bytes(py,times,delays,rates,start_s,cadence_s,generation,aet,segment_samples,
        overlap_samples,segment_count,window,detrend_mean,bins,frequencies,rank,measure,
        response,selection(&ranges)?,max_working_bytes,max_terms)
}

/// Block band of either topology, in the native block_band row layout. Empty
/// clock gains select the reduced OMS/TM drivers. Other inputs follow
/// split_carrier_covariance, with bandwidth and workers instead of ranges.
#[pyfunction]
#[pyo3(signature=(times,delays,rates,start_s,cadence_s,generation,aet,segment_samples,overlap_samples,
    segment_count,window,detrend_mean,bins,frequencies,rank,measure,clock_gains,optical_ratios,
    modulation_ratios,bandwidth,workers,max_working_bytes,max_terms,drift=None,ranging=None,locking=None,filter=None))]
pub fn covariance_band<'py>(py:Python<'py>,times:Vec<f64>,delays:Vec<[f64;6]>,
    rates:Vec<[f64;6]>,start_s:f64,cadence_s:f64,generation:usize,aet:bool,
    segment_samples:usize,overlap_samples:usize,segment_count:usize,window:&str,
    detrend_mean:bool,bins:Vec<usize>,frequencies:Vec<f64>,rank:usize,measure:&[u8],
    clock_gains:Vec<f64>,optical_ratios:Vec<f64>,modulation_ratios:Vec<f64>,
    bandwidth:usize,workers:usize,max_working_bytes:usize,max_terms:usize,
    drift:Option<(Vec<f64>,f64,bool)>,ranging:Option<([f64;6],[f64;6],f64)>,locking:Option<[u8;6]>,filter:Option<(Vec<f64>,Vec<f64>,f64)>)->PyResult<Bound<'py,PyBytes>>{
    let response=if clock_gains.is_empty(){
        if !optical_ratios.is_empty() || !modulation_ratios.is_empty() || drift.is_some() || ranging.is_some() || locking.is_some() || filter.is_some(){
            return Err(PyValueError::new_err("carrier calibration requires clock gains"));
        }
        LinkResponse::secondary()
    }else{
        let optical=optical_ratios.as_slice().try_into().map_err(|_|PyValueError::new_err("expected 6 optical ratios"))?;
        eta(&clock_gains,optical,&modulation_ratios,drift,ranging,locking,filter)?
    };
    pack_bytes(py,times,delays,rates,start_s,cadence_s,generation,aet,segment_samples,
        overlap_samples,segment_count,window,detrend_mean,bins,frequencies,rank,measure,
        response,Selection::Band{bandwidth,workers},max_working_bytes,max_terms)
}

/// Retarded XYZ paths of chosen drivers, as f64 rows (sample, channel, driver
/// position, delay, weight, Doppler factor). Calibration as in
/// split_carrier_covariance, without filter; separate_light keeps received
/// light apart from processing delays, as a filter needs.
#[pyfunction]
#[pyo3(signature=(times,delays,rates,start_s,cadence_s,generation,count,drivers,clock_gains,
    optical_ratios,modulation_ratios,max_paths,drift=None,ranging=None,locking=None,separate_light=false))]
pub fn driver_paths<'py>(py:Python<'py>,times:Vec<f64>,delays:Vec<[f64;6]>,rates:Vec<[f64;6]>,
    start_s:f64,cadence_s:f64,generation:usize,count:usize,drivers:Vec<usize>,clock_gains:Vec<f64>,
    optical_ratios:[f64;6],modulation_ratios:Vec<f64>,max_paths:usize,drift:Option<(Vec<f64>,f64,bool)>,
    ranging:Option<([f64;6],[f64;6],f64)>,locking:Option<[u8;6]>,separate_light:bool)->PyResult<Bound<'py,PyBytes>>{
    let ranging=ranging.or(separate_light.then_some(([0.;6],[0.;6],0.)));
    let response=eta(&clock_gains,&optical_ratios,&modulation_ratios,drift,ranging,locking,None)?;
    let paths=py.allow_threads(||{
        let table=DelayTable::new(&times,&delays,&rates)?;
        lisa_tdi_kernels::retarded::driver_paths(&table,&response,start_s,cadence_s,generation,count,&drivers,max_paths)
    }).map_err(|e|match e{
        Error::Allocation=>PyMemoryError::new_err("driver paths exceed the path budget"),
        _=>PyValueError::new_err(format!("native driver paths: {e:?}")),
    })?;
    PyBytes::new_with(py,paths.len()*48,|buf|{
        for (row,p) in buf.chunks_exact_mut(48).zip(&paths){
            let v=[p.sample as f64,p.channel as f64,p.driver as f64,p.delay_s,p.weight,p.doppler];
            for (dst,x) in row.chunks_exact_mut(8).zip(v){dst.copy_from_slice(&x.to_le_bytes());}
        }
        Ok(())
    })
}

fn decode(bytes:&[u8])->PyResult<Vec<f64>>{
    if bytes.len()%8!=0{return Err(PyValueError::new_err("expected little-endian f64 bytes"));}
    let mut v=Vec::new();
    v.try_reserve_exact(bytes.len()/8).map_err(|_|PyMemoryError::new_err("band allocation failed"))?;
    v.extend(bytes.chunks_exact(8).map(|c|f64::from_le_bytes(c.try_into().unwrap())));
    Ok(v)
}
fn encode<'py>(py:Python<'py>,values:Vec<f64>)->PyResult<Bound<'py,PyBytes>>{
    PyBytes::new_with(py,values.len()*8,|buf|{
        for (dst,v) in buf.chunks_exact_mut(8).zip(values){dst.copy_from_slice(&v.to_le_bytes());}
        Ok(())
    })
}
fn band_error(e:Error)->PyErr{
    match e{
        Error::Allocation=>PyMemoryError::new_err("block band exceeds numeric byte budget"),
        Error::NotPositive=>PyValueError::new_err("block band is not resolved positive definite; increase the bandwidth"),
        _=>PyValueError::new_err(format!("native block band: {e:?}")),
    }
}

/// Cholesky factor of a covariance_band result, in the same layout.
#[pyfunction]
pub fn band_cholesky<'py>(py:Python<'py>,band:&[u8],segments:usize,width:usize,bandwidth:usize,
    max_working_bytes:usize,max_terms:usize)->PyResult<Bound<'py,PyBytes>>{
    // The decoded band and the packed output coexist with the factor.
    let budget=band.len().checked_mul(2).and_then(|v|max_working_bytes.checked_sub(v))
        .ok_or_else(||band_error(Error::Allocation))?;
    let values=decode(band)?;
    let factor=py.allow_threads(||block_band::cholesky(&values,Shape{segments,width,bandwidth},budget,max_terms))
        .map_err(band_error)?;
    encode(py,factor)
}

#[pyfunction]
pub fn band_gaussian_nll(py:Python<'_>,data:&[u8],factor:&[u8],segments:usize,width:usize,
    bandwidth:usize)->PyResult<f64>{
    let (data,factor)=(decode(data)?,decode(factor)?);
    py.allow_threads(||block_band::gaussian_nll(&data,&factor,Shape{segments,width,bandwidth})).map_err(band_error)
}

fn eta(gains:&[f64],optical:&[f64;6],modulation:&[f64],drift:Option<(Vec<f64>,f64,bool)>,
    ranging:Option<([f64;6],[f64;6],f64)>,locking:Option<[u8;6]>,filter:Option<(Vec<f64>,Vec<f64>,f64)>)->PyResult<LinkResponse>{
    let shape=||PyValueError::new_err("expected 18 gains, or 30 gains with 6 modulation ratios");
    let failed=|e|PyValueError::new_err(format!("native split carrier response: {e:?}"));
    let mut response=if modulation.is_empty(){
        if drift.is_some(){return Err(shape());}
        split_carrier::eta_response(gains.try_into().map_err(|_|shape())?,optical)
    }else{
        let gains=gains.try_into().map_err(|_|shape())?;
        let modulation=modulation.try_into().map_err(|_|shape())?;
        match &drift{
            None=>split_carrier::clock_corrected_response(gains,optical,modulation),
            Some((rates,reference_s,tracked))=>split_carrier::drifting_response(gains,optical,modulation,
                rates.as_slice().try_into().map_err(|_|PyValueError::new_err("expected 30 gain rates"))?,
                *reference_s,*tracked),
        }
    }.map_err(failed)?;
    if let Some(codes)=locking{
        use split_carrier::Lock;
        let mut locks=[Lock::Cavity;6];
        for (lock,code) in locks.iter_mut().zip(codes){
            *lock=match code{0=>Lock::Cavity,1=>Lock::Distant,2=>Lock::Adjacent,
                _=>return Err(PyValueError::new_err("unknown laser lock"))};
        }
        response=split_carrier::with_locking(response,gains,optical,&locks,
            drift.as_ref().map(|d|(d.0.as_slice(),d.1))).map_err(failed)?;
    }
    // A filter needs received light apart from processing delays, even exact.
    let exact=filter.as_ref().map(|_|([0.;6],[0.;6],0.));
    let Some((bias_s,rate,reference_s))=ranging.or(exact) else{return Ok(response);};
    let modulation=if modulation.is_empty(){None}else{Some(modulation.try_into().map_err(|_|shape())?)};
    split_carrier::with_ranging_error(response,gains,optical,modulation,&bias_s,&rate,reference_s)
        .and_then(|r|match &filter{
            Some((taps,lags_s,shift_hz))=>split_carrier::with_filter(r,taps,lags_s,*shift_hz),
            None=>Ok(r),
        }).map_err(failed)
}

fn pack_bytes<'py>(py:Python<'py>,times:Vec<f64>,delays:Vec<[f64;6]>,
    rates:Vec<[f64;6]>,start_s:f64,cadence_s:f64,generation:usize,aet:bool,
    segment_samples:usize,overlap_samples:usize,segment_count:usize,window:&str,
    detrend_mean:bool,bins:Vec<usize>,frequencies:Vec<f64>,rank:usize,factors:&[u8],
    response:LinkResponse,select:Selection,max_working_bytes:usize,max_terms:usize)
    ->PyResult<Bound<'py,PyBytes>>{
    let size=frequencies.len().checked_mul(response.drivers)
        .and_then(|v|v.checked_mul(if rank==0{8}else{rank.checked_mul(16)?})).ok_or_else(||PyMemoryError::new_err("factor size overflow"))?;
    if factors.len()!=size{return Err(PyValueError::new_err("invalid spectral measure byte length"));}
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
        if rank==0{InputMeasure::Independent(values)}else{InputMeasure::Factor{rank,values}},response,select,budget,max_terms)
}

fn pack_covariance<'py>(py:Python<'py>,times:Vec<f64>,delays:Vec<[f64;6]>,
    rates:Vec<[f64;6]>,start_s:f64,cadence_s:f64,generation:usize,aet:bool,
    segment_samples:usize,overlap_samples:usize,segment_count:usize,window:&str,
    detrend_mean:bool,bins:Vec<usize>,frequencies:Vec<f64>,measure:InputMeasure,response:LinkResponse,
    select:Selection,max_working_bytes:usize,max_terms:usize)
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
        let (left,right)=match select{
            Selection::All=>(all,all),
            Selection::Tile(left,right)=>(left,right),
            Selection::Band{bandwidth,workers}=>return block_band::covariance(&table,&response,start_s,
                cadence_s,generation,aet,&g,&frequencies,measure,bandwidth,workers,budget,max_terms),
        };
        covariance_modes(&table,&response,start_s,cadence_s,generation,aet,&g,&frequencies,
            measure,left,right,budget,max_terms)
    }).map_err(|e|match e{Error::Allocation=>PyMemoryError::new_err("spectral covariance exceeds numeric byte budget"),
        _=>PyValueError::new_err(format!("native spectral covariance: {e:?}"))})?;
    encode(py,values)
}
