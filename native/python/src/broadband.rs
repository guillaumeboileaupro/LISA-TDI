// SPDX-License-Identifier: GPL-3.0-only
use lisa_tdi_kernels::{broadband::{self, Frame, SampledStrain}, velocity, orbit::{Constellation, Orbit, Vector}, Error};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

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
    fn new(py:Python<'_>,values:Vec<Pair>,start_s:f64,cadence_s:f64,derivatives:Option<Vec<Pair>>)->PyResult<Self>{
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
    #[allow(clippy::too_many_arguments)]
    fn links(&self,py:Python<'_>,geometry:PyRef<'_, NativeConstellation>,times:Vec<f64>,
             u:Vector,v:Vector,k:Vector,workers:usize)->PyResult<(Vec<[f64;6]>,Vec<[bool;6]>)>{
        let frame=Frame::new(u,v,k).map_err(err)?;
        let geometry=&geometry.geometry;
        py.allow_threads(||broadband::link_response(geometry,&self.strain,frame,&times,workers))
            .map(|r|r.into_iter().map(|x|(x.values,x.valid)).unzip()).map_err(err)
    }
    #[allow(clippy::too_many_arguments)]
    fn xyz(&self,py:Python<'_>,geometry:PyRef<'_, NativeConstellation>,times:Vec<f64>,
           u:Vector,v:Vector,k:Vector,generation:usize,workers:usize)->PyResult<(Vec<[f64;3]>,Vec<[bool;3]>)>{
        let frame=Frame::new(u,v,k).map_err(err)?;
        let geometry=&geometry.geometry;
        py.allow_threads(||broadband::xyz_response(geometry,&self.strain,frame,&times,generation,workers))
            .map(|r|r.into_iter().map(|x|(x.values,x.valid)).unzip()).map_err(err)
    }
    /// O(v/c) correction only, for the selected parts.
    #[allow(clippy::too_many_arguments)]
    fn velocity_links(&self,py:Python<'_>,geometry:PyRef<'_, NativeConstellation>,times:Vec<f64>,
             u:Vector,v:Vector,k:Vector,parts:[bool;4],workers:usize)->PyResult<(Vec<[f64;6]>,Vec<[bool;6]>)>{
        let frame=Frame::new(u,v,k).map_err(err)?;
        let geometry=&geometry.geometry;
        py.allow_threads(||velocity::link_correction(geometry,&self.strain,frame,&times,parts,workers))
            .map(|r|r.into_iter().map(|x|(x.values,x.valid)).unzip()).map_err(err)
    }
    #[allow(clippy::too_many_arguments)]
    fn velocity_xyz(&self,py:Python<'_>,geometry:PyRef<'_, NativeConstellation>,times:Vec<f64>,
           u:Vector,v:Vector,k:Vector,parts:[bool;4],generation:usize,workers:usize)->PyResult<(Vec<[f64;3]>,Vec<[bool;3]>)>{
        let frame=Frame::new(u,v,k).map_err(err)?;
        let geometry=&geometry.geometry;
        py.allow_threads(||velocity::xyz_correction(geometry,&self.strain,frame,&times,parts,generation,workers))
            .map(|r|r.into_iter().map(|x|(x.values,x.valid)).unzip()).map_err(err)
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
