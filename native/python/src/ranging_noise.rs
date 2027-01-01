// SPDX-License-Identifier: GPL-3.0-only
use crate::broadband::err;
use lisa_tdi_kernels::{ranging_noise::{Nodes,RangingLaser},split_carrier::Lock,Error};
use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;

#[pyclass(frozen)]
pub struct NativeRangingLaser {model:RangingLaser}

#[pyclass(frozen)]
pub struct NativeRangingNodes {nodes:Nodes}

fn six(py:Python<'_>,array:&Bound<'_,PyAny>)->PyResult<Vec<[f64;6]>>{
    let buffer=PyBuffer::<f64>::get(array)?;
    if buffer.shape().last()!=Some(&6){return Err(err(Error::InvalidInput));}
    Ok(buffer.to_vec(py)?.as_chunks::<6>().0.to_vec())
}

#[pymethods]
impl NativeRangingLaser{
    #[new]
    fn new(light_times_s:[f64;6],locks:[u8;6],generation:usize)->PyResult<Self>{
        let mut beams=[Lock::Cavity;6];
        for (b,k) in beams.iter_mut().zip(locks){
            *b=match k{0=>Lock::Cavity,1=>Lock::Distant,2=>Lock::Adjacent,_=>return Err(err(Error::InvalidInput))};
        }
        Ok(Self{model:RangingLaser::new(light_times_s,beams,generation).map_err(err)?})
    }
    #[getter]
    fn width(&self)->usize{self.model.width()}
    fn nodes(&self,py:Python<'_>,frequencies:&Bound<'_,PyAny>,laser_psd:&Bound<'_,PyAny>,workers:usize)->PyResult<NativeRangingNodes>{
        let g=PyBuffer::<f64>::get(frequencies)?.to_vec(py)?;
        let psd=six(py,laser_psd)?;
        Ok(NativeRangingNodes{nodes:py.allow_threads(||self.model.nodes(&g,&psd,workers)).map_err(err)?})
    }
    /// Add nodes to sums, shape (frequencies, width), in place.
    fn accumulate(&self,py:Python<'_>,nodes:PyRef<'_,NativeRangingNodes>,ranging_psd:&Bound<'_,PyAny>,
                  sums:&Bound<'_,PyAny>,workers:usize)->PyResult<()>{
        let psd=six(py,ranging_psd)?;
        let buffer=PyBuffer::<f64>::get(sums)?;
        let mut values=buffer.to_vec(py)?;
        let nodes=&nodes.nodes;
        py.allow_threads(||self.model.accumulate(nodes,&psd,&mut values,workers)).map_err(err)?;
        buffer.copy_from_slice(py,&values)
    }
    /// Fill out, shape (frequencies, 9, 2), with the XYZ matrix of each one.
    fn csd(&self,py:Python<'_>,frequencies:&Bound<'_,PyAny>,step_hz:f64,sums:&Bound<'_,PyAny>,out:&Bound<'_,PyAny>)->PyResult<()>{
        let f=PyBuffer::<f64>::get(frequencies)?.to_vec(py)?;
        let sums=PyBuffer::<f64>::get(sums)?.to_vec(py)?;
        let rows=self.model.csd(&f,step_hz,&sums).map_err(err)?;
        let flat=rows.iter().flatten().flatten().flat_map(|z|[z.re,z.im]).collect::<Vec<_>>();
        PyBuffer::<f64>::get(out)?.copy_from_slice(py,&flat)
    }
}
