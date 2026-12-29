# SPDX-License-Identifier: GPL-3.0-only
"""Finite retarded fractional-frequency sampled response for GW-Core.

The two explicit inputs are calibrated link measurements or independent
OMS/test-mass fractional-frequency drivers (a reduced secondary model).
Neither represents laser/clock noise or a direct sky-to-link response. Interpolation
stencils may need declared posthistory even though light propagation is
physically retarded.
"""
from dataclasses import dataclass
import hashlib
import struct

import numpy as np

from gw_core.periodogram import Observable
from gw_core.time_varying_fourier import TimeVaryingFourierContract, SampledLinearResponseContract

from .optical_links import LINKS
from .retarded import TabulatedDelays

SECONDARY_CHANNELS = tuple(f"{source}_{link}" for source in ("OMS", "TM") for link in LINKS)


@dataclass(frozen=True,eq=False)
class CompiledMichelsonResponse:
    contract: SampledLinearResponseContract
    reception_start_s: float
    cadence_s: float
    generation: int
    interpolation_degree: int
    delay_table_sha256: str
    _values: bytes

    @property
    def values(self):
        return np.frombuffer(self._values,dtype="<f8").reshape(self.contract.response_shape)

    @property
    def prehistory_samples(self):
        return self.contract.delays[-1]-self.contract.lookahead_samples


def compile_michelson_response(observation,delays,*,grid_zero_s,generation,degree,
                                latent_stationary_assumption_id,max_working_bytes,max_tap_terms):
    """Compile the original noncommuting beam paths with centered stencils.

    Observation's first sample index is relative to grid_zero_s in the
    delay table's local time coordinate. The adapter does not move that
    index. Output labels must be ordered XYZ or AET. The returned contract
    binds exact link order and includes the required pre/post-history.
    """
    return _compile_response(observation,delays,grid_zero_s=grid_zero_s,generation=generation,
                             degree=degree,latent_stationary_assumption_id=latent_stationary_assumption_id,
                             max_working_bytes=max_working_bytes,max_tap_terms=max_tap_terms,
                             secondary=False)


def compile_secondary_response(observation,delays,*,grid_zero_s,generation,degree,
                               latent_stationary_assumption_id,max_working_bytes,max_tap_terms):
    """Compile reduced secondary noise directly from twelve stationary drivers.

    eta_i = OMS_i + TM_i + D_i TM_reverse(i), with D_i the differentiated
    retarded argument in fractional-frequency units. The final composed
    argument is interpolated once. OMS and TM are in sender-receiver
    LINKS order; the caller must supply the primitive covariance, not the
    covariance of six already delayed link measurements.
    """
    return _compile_response(observation,delays,grid_zero_s=grid_zero_s,generation=generation,
                             degree=degree,latent_stationary_assumption_id=latent_stationary_assumption_id,
                             max_working_bytes=max_working_bytes,max_tap_terms=max_tap_terms,
                             secondary=True)


def _compile_response(observation,delays,*,grid_zero_s,generation,degree,
                      latent_stationary_assumption_id,max_working_bytes,max_tap_terms,secondary):
    if (not isinstance(observation,TimeVaryingFourierContract) or
            observation.observable is not Observable.FRACTIONAL_FREQUENCY or
            observation.channels not in (("X","Y","Z"),("A","E","T"))):
        raise ValueError("expected ordered fractional-frequency XYZ or AET observation")
    if not isinstance(delays,TabulatedDelays):
        raise ValueError("explicit directed tabulated light times required")
    if (type(generation) is not int or generation not in (1,2) or
            type(degree) is not int or not 3<=degree<=31 or degree%2!=1 or
            type(max_working_bytes) is not int or max_working_bytes<0 or
            type(max_tap_terms) is not int or max_tap_terms<0 or
            not np.isfinite(grid_zero_s)):
        raise ValueError("invalid bounded interpolation configuration")
    if not isinstance(latent_stationary_assumption_id,str) or not latent_stationary_assumption_id.strip():
        raise ValueError("explicit stationary Gaussian link assumption ID required")
    g=observation.geometry
    cadence=1./g.sampling.sample_axis.sample_rate_hz
    start=float(grid_zero_s+cadence*observation.first_sample_index)
    if not np.isfinite(start) or not np.isfinite(cadence) or cadence<=0:
        raise ValueError("invalid local reception grid")
    if secondary:
        from lisa_tdi_native import sampled_secondary_tap_plan as compile_native
        latent_channels = SECONDARY_CHANNELS
    else:
        from lisa_tdi_native import sampled_michelson_tap_plan as compile_native
        latent_channels = LINKS
    # Charge numeric output and copy in the native boundary; delay table
    # is caller-owned, and Python list conversion is not zero-copy.
    pre,post,raw=compile_native(delays.times_s.tolist(),
        delays.light_times_s.tolist(),delays.light_time_rates.tolist(),
        start,cadence,g.used_samples,generation,True,observation.channels==("A","E","T"),
        degree,max_working_bytes,max_tap_terms)
    digest=hashlib.sha256()
    for array in (delays.times_s,delays.light_times_s,delays.light_time_rates):
        digest.update(np.asarray(array,dtype="<f8",order="C").tobytes())
    table_hash=digest.hexdigest()
    identity=hashlib.sha256()
    identity.update(bytes.fromhex(table_hash))
    identity.update(struct.pack("<ddQQ",start,cadence,generation,degree))
    identity.update("/".join(observation.channels).encode("ascii"))
    identity.update(hashlib.sha256(raw).digest())
    if secondary:
        identity.update(b"reduced-secondary-OMS-TM-v1")
    response=SampledLinearResponseContract(observation,latent_channels,Observable.FRACTIONAL_FREQUENCY,
                    tuple(range(pre+post+1)),("LISA sampled secondary " if secondary else "LISA sampled Michelson ")+identity.hexdigest(),
                    latent_stationary_assumption_id,lookahead_samples=post)
    return CompiledMichelsonResponse(response,start,cadence,generation,degree,table_hash,raw)
