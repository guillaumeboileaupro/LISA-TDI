// SPDX-License-Identifier: GPL-3.0-only
use lisa_tdi_kernels::{isotropic_xyz,PathTerm,SkyNode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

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
    Ok(())
}
