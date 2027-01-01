// SPDX-License-Identifier: GPL-3.0-only
use crate::broadband::{err,NativeConstellation,States};
use lisa_tdi_kernels::{orbit::Orbit,relativistic::{light_times,pseudoranges,Body,Clocks},Error};
use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;

#[pyclass(frozen)]
pub struct NativeBodies {bodies:Vec<Body>}

#[pyclass(frozen)]
pub struct NativeClocks {clocks:Clocks}

fn fill<const N:usize>(py:Python<'_>,times:&Bound<'_,PyAny>,out:&Bound<'_,PyAny>,
    kernel:impl Fn(&[f64])->Result<Vec<[f64;N]>,Error>+Sync)->PyResult<()>{
    let times=PyBuffer::<f64>::get(times)?.to_vec(py)?;
    let rows=py.allow_threads(||kernel(&times)).map_err(err)?;
    PyBuffer::<f64>::get(out)?.copy_from_slice(py,rows.as_flattened())
}

#[pymethods]
impl NativeBodies{
    #[new]
    fn new(bodies:Vec<(f64,States)>)->PyResult<Self>{
        let bodies=bodies.into_iter().map(|(gm,(t,p,v))|Ok(Body{gm,orbit:Orbit::new(t,p,v)?}))
            .collect::<Result<Vec<_>,Error>>().map_err(err)?;
        Ok(Self{bodies})
    }
    fn light_times(&self,py:Python<'_>,geometry:PyRef<'_,NativeConstellation>,times:&Bound<'_,PyAny>,
                   out:&Bound<'_,PyAny>,workers:usize)->PyResult<()>{
        let geometry=&geometry.geometry;
        fill(py,times,out,|t|light_times(geometry,&self.bodies,t,workers))
    }
    fn clocks(&self,py:Python<'_>,geometry:PyRef<'_,NativeConstellation>,zero_s:f64,start_s:f64,stop_s:f64,
              panel_s:f64)->PyResult<NativeClocks>{
        let geometry=&geometry.geometry;
        py.allow_threads(||Clocks::new(geometry,&self.bodies,zero_s,start_s,stop_s,panel_s))
            .map(|clocks|NativeClocks{clocks}).map_err(err)
    }
    fn pseudoranges(&self,py:Python<'_>,geometry:PyRef<'_,NativeConstellation>,clocks:PyRef<'_,NativeClocks>,
                    times:&Bound<'_,PyAny>,out:&Bound<'_,PyAny>,workers:usize)->PyResult<()>{
        let (geometry,clocks)=(&geometry.geometry,&clocks.clocks);
        fill(py,times,out,|t|pseudoranges(geometry,&self.bodies,clocks,t,workers))
    }
}
