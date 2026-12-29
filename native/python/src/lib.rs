// SPDX-License-Identifier: GPL-3.0-only
use lisa_tdi_kernels::{isotropic_xyz,PathTerm,SkyNode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
mod broadband;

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

#[pymodule]
fn lisa_tdi_native(module: &Bound<'_,PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(isotropic_covariance,module)?)?;
    module.add_function(wrap_pyfunction!(sampled_michelson,module)?)?;
    module.add_class::<broadband::NativeConstellation>()?;
    module.add_class::<broadband::NativeSampledStrain>()?;
    module.add_class::<broadband::NativeFrozenSkyTransfer>()?;
    module.add_class::<broadband::NativePreparedSkyPaths>()?;
    Ok(())
}

#[pyfunction]
#[pyo3(signature=(samples, times, delays, rates, start_s, cadence_s, generation, fractional_frequency, degree, workers))]
fn sampled_michelson(py: Python<'_>, samples: Vec<[f64;6]>, times: Vec<f64>,
                     delays: Vec<[f64;6]>, rates: Vec<[f64;6]>, start_s: f64,
                     cadence_s: f64, generation: usize, fractional_frequency: bool,
                     degree: usize, workers: usize) -> PyResult<(Vec<[f64;3]>,Vec<[bool;3]>)> {
    use lisa_tdi_kernels::retarded::{DelayTable,SampleGrid,Observable,michelson_xyz};
    let rows=py.allow_threads(move || {
        let table=DelayTable::new(&times,&delays,&rates)?;
        let observable=if fractional_frequency {Observable::FractionalFrequency} else {Observable::Phase};
        michelson_xyz(&samples,&table,SampleGrid{start_s,cadence_s,generation,observable,degree,workers})
    }).map_err(|e|PyValueError::new_err(format!("native retarded TDI: {e:?}")))?;
    Ok(rows.into_iter().map(|r|(r.xyz,r.valid)).unzip())
}
