// SPDX-License-Identifier: GPL-3.0-only
use lisa_tdi_kernels::{broadband::{self, Frame, ResponseRow, SampledStrain}, velocity, orbit::{Constellation, Orbit, Vector}, Error};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::buffer::PyBuffer;

pub(crate) type States=(Vec<f64>,Vec<Vector>,Vec<Vector>);
type Pair=[f64;2];

pub(crate) fn err(e:Error)->PyErr{PyValueError::new_err(format!("native LISA geometry/broadband: {e:?}"))}

#[pyclass(frozen)]
pub struct NativeConstellation { pub(crate) geometry:Constellation }

#[pymethods]
impl NativeConstellation {
    #[new]
    fn new(py:Python<'_>,states:Vec<States>)->PyResult<Self>{
        let geometry=py.allow_threads(move ||{
            let orbits=states.into_iter().map(|(t,p,v)|Orbit::new(t,p,v)).collect::<Result<Vec<_>,_>>()?;
            let ordered=orbits.try_into().map_err(|_|Error::InvalidInput)?;
            Ok(Constellation::new(ordered))
        }).map_err(err)?;
        Ok(Self{geometry})
    }
    fn state(&self,py:Python<'_>,spacecraft:usize,times:Vec<f64>)->PyResult<(Vec<Vector>,Vec<Vector>)>{
        py.allow_threads(|| times.iter().map(|&t|self.geometry.state(spacecraft,t))
                         .collect::<Result<Vec<_>,_>>().map(|v|v.into_iter().unzip())).map_err(err)
    }
    /// Path terms for the sky kernels, see stochastic::sky_terms.
    fn sky_terms(&self,epoch:f64,generation:usize)->PyResult<Vec<crate::Term>>{
        Ok(lisa_tdi_kernels::stochastic::sky_terms(&self.geometry,epoch,generation).map_err(err)?.into_iter()
            .map(|t|(t.channel,t.signed_jacobian,t.offset_s,t.tau_s,t.receiver_offset_m,t.direction)).collect())
    }
    fn delays(&self,py:Python<'_>,link:usize,times:Vec<f64>)->PyResult<(Vec<f64>,Vec<f64>)>{
        py.allow_threads(|| times.iter().map(|&t|self.geometry.light_cone(link,t).map(|c|(c.tau_s,c.rate)))
                         .collect::<Result<Vec<_>,_>>().map(|v|v.into_iter().unzip())).map_err(err)
    }
}

#[pyclass(frozen)]
pub struct NativeSampledStrain { strain:SampledStrain }

#[pymethods]
impl NativeSampledStrain{
    #[new]
    #[pyo3(signature=(values,start_s,cadence_s,derivatives=None))]
    fn new(py:Python<'_>,values:&Bound<'_,PyAny>,start_s:f64,cadence_s:f64,derivatives:Option<&Bound<'_,PyAny>>)->PyResult<Self>{
        let values=pairs(py,values)?;
        let derivatives=derivatives.map(|m|pairs(py,m)).transpose()?;
        let strain=py.allow_threads(|| SampledStrain::new(&values,start_s,cadence_s,derivatives.as_deref()))
            .map_err(err)?;
        Ok(Self{strain})
    }
    fn mean_derivative(&self,py:Python<'_>,right:Vec<f64>,duration:Vec<f64>)->PyResult<(Vec<Pair>,Vec<bool>)>{
        if right.len()!=duration.len(){return Err(err(Error::InvalidInput));}
        py.allow_threads(|| right.iter().zip(&duration).map(|(&q,&d)|
            self.strain.mean_derivative(q,d).map(|value|match value{
                Some(x)=>(x,true),None=>([f64::NAN;2],false)
            })).collect::<Result<Vec<_>,_>>().map(|v|v.into_iter().unzip())).map_err(err)
    }
}

/// Two-column float64 array; the copy lets Rust run without the interpreter lock.
fn pairs(py:Python<'_>,array:&Bound<'_,PyAny>)->PyResult<Vec<Pair>>{
    let buffer=PyBuffer::<f64>::get(array)?;
    if buffer.dimensions()!=2 || buffer.shape()[1]!=2{return Err(err(Error::InvalidInput));}
    let mut out=vec![[0.;2];buffer.shape()[0]];
    buffer.copy_to_slice(py,out.as_flattened_mut())?;
    Ok(out)
}

/// One block of a sampled strain response. `origin` and `total` place the
/// strain samples in the record; `parts` selects the O(v/c) correction.
#[derive(FromPyObject)]
pub struct StrainBlock{
    start_s:f64,cadence_s:f64,origin:usize,total:usize,u:Vector,v:Vector,k:Vector,
    generation:Option<usize>,parts:Option<[bool;4]>,workers:usize,
}

/// Fill out with the six links, or X/Y/Z if a generation is given; NaN where
/// not supported. Returns false, without output, if more samples are needed.
#[pyfunction]
#[pyo3(signature=(geometry,strain,derivatives,times,out,block))]
pub fn strain_response_block(py:Python<'_>,geometry:PyRef<'_,NativeConstellation>,strain:&Bound<'_,PyAny>,
        derivatives:Option<&Bound<'_,PyAny>>,times:&Bound<'_,PyAny>,out:&Bound<'_,PyAny>,block:StrainBlock)->PyResult<bool>{
    let frame=Frame::new(block.u,block.v,block.k).map_err(err)?;
    let h=pairs(py,strain)?;
    let m=derivatives.map(|m|pairs(py,m)).transpose()?;
    let times=PyBuffer::<f64>::get(times)?.to_vec(py)?;
    let output=PyBuffer::<f64>::get(out)?;
    let width=if block.generation.is_some(){3}else{6};
    if output.dimensions()!=2 || output.shape()!=[times.len(),width]{return Err(err(Error::InvalidInput));}
    let geometry=&geometry.geometry;
    fn flat<const N:usize>(rows:Vec<ResponseRow<N>>)->Vec<f64>{rows.iter().flat_map(|r|r.values).collect()}
    let result=py.allow_threads(||{
        let s=SampledStrain::window(&h,block.start_s,block.cadence_s,m.as_deref(),block.origin,block.total)?;
        let w=block.workers;
        match (block.generation,block.parts){
            (None,None)=>broadband::link_response(geometry,&s,frame,&times,w).map(flat),
            (None,Some(p))=>velocity::link_correction(geometry,&s,frame,&times,p,w).map(flat),
            (Some(g),None)=>broadband::xyz_response(geometry,&s,frame,&times,g,w).map(flat),
            (Some(g),Some(p))=>velocity::xyz_correction(geometry,&s,frame,&times,p,g,w).map(flat),
        }
    });
    match result{
        Ok(values)=>output.copy_from_slice(py,&values).map(|_|true),
        Err(Error::Window)=>Ok(false),
        Err(e)=>Err(err(e)),
    }
}

use lisa_tdi_kernels::{stochastic::{FrozenSkyTransfer, PreparedSkyPaths}, SkyNode};
use pyo3::types::PyBytes;

type SkyTuple = (Vector,Vector,Vector,f64);

#[pyclass(frozen)]
pub struct NativeFrozenSkyTransfer { inner: FrozenSkyTransfer }

#[pymethods]
impl NativeFrozenSkyTransfer {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(py: Python<'_>, geometry: PyRef<'_, NativeConstellation>, epoch: f64,
           frequencies: Vec<f64>, sky: Vec<SkyTuple>, generation: usize,
           workers: usize, max_transfer_bytes: usize) -> PyResult<Self> {
        let nodes = sky.into_iter().map(|(k,u,v,weight_sr)| SkyNode{k,u,v,weight_sr}).collect::<Vec<_>>();
        let geometry = &geometry.geometry;
        let inner = py.allow_threads(|| FrozenSkyTransfer::new(geometry,epoch,&frequencies,
            &nodes,generation,workers,max_transfer_bytes)).map_err(err)?;
        Ok(Self{inner})
    }
    #[getter]
    fn transfer_bytes(&self) -> usize { self.inner.transfer_bytes() }

    fn project<'py>(&self, py: Python<'py>, coefficients: &Bound<'_,PyBytes>,
                    workers: usize) -> PyResult<Bound<'py,PyBytes>> {
        let input = coefficients.as_bytes();
        let values = py.allow_threads(|| self.inner.project(input,workers)).map_err(err)?;
        let bytes = values.len().checked_mul(48).ok_or_else(||err(Error::Allocation))?;
        PyBytes::new_with(py,bytes,|out| {
            for (dst,value) in out.chunks_exact_mut(16).zip(values.into_iter().flatten()) {
                dst[..8].copy_from_slice(&value.re.to_le_bytes());
                dst[8..].copy_from_slice(&value.im.to_le_bytes());
            }
            Ok(())
        })
    }
}

#[pyclass(frozen)]
pub struct NativePreparedSkyPaths { inner: PreparedSkyPaths }

#[pymethods]
impl NativePreparedSkyPaths {
    #[new]
    fn new(py:Python<'_>,geometry:PyRef<'_,NativeConstellation>,times:Vec<f64>,
           generation:usize,workers:usize,max_geometry_bytes:usize)->PyResult<Self> {
        let geometry=&geometry.geometry;
        let inner=py.allow_threads(move ||PreparedSkyPaths::new(geometry,times,generation,
            workers,max_geometry_bytes)).map_err(err)?;
        Ok(Self{inner})
    }
    #[getter]
    fn geometry_bytes(&self)->usize {self.inner.geometry_bytes()}
    fn support_bounds(&self)->(f64,f64) {self.inner.support_bounds()}
    fn response(&self,py:Python<'_>,strain:PyRef<'_,NativeSampledStrain>,
                u:Vector,v:Vector,k:Vector,workers:usize)->PyResult<(Vec<[f64;3]>,Vec<[bool;3]>)> {
        let frame=Frame::new(u,v,k).map_err(err)?;
        let strain=&strain.strain;
        py.allow_threads(|| self.inner.response(strain,frame,workers))
            .map(|r|r.into_iter().map(|x|(x.values,x.valid)).unzip()).map_err(err)
    }
}
