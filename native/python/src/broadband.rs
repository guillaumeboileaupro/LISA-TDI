// SPDX-License-Identifier: GPL-3.0-only
use lisa_tdi_kernels::{broadband::{self, Frame, SampledStrain}, orbit::{Constellation, Orbit, Vector}, Error};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type States=(Vec<f64>,Vec<Vector>,Vec<Vector>);
type Pair=[f64;2];

fn err(e:Error)->PyErr{PyValueError::new_err(format!("native LISA geometry/broadband: {e:?}"))}

#[pyclass(frozen)]
pub struct NativeConstellation { geometry:Constellation }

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
}
