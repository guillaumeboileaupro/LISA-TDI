# SPDX-License-Identifier: GPL-3.0-only
"""Check installed LISA-TDI packages, without the repository on the path.

Run it with the Python of the installation: python -I check_installation.py
"""
from importlib.metadata import version
from pathlib import Path
import platform
import sysconfig

import numpy as np
import gw_constants
import gw_core
import lisa_tdi
import lisa_tdi_native
from lisa_tdi.michelson import Measurement, michelson_xyz
from lisa_tdi.native_retarded import michelson_xyz_native
from lisa_tdi.retarded import TabulatedDelays

site = {Path(sysconfig.get_path(k)).resolve() for k in ("purelib","platlib")}
for module in (gw_constants,gw_core,lisa_tdi,lisa_tdi_native):
    assert site & set(Path(module.__file__).resolve().parents),f"{module.__file__} is not installed"
t = np.arange(-100.,1100.,100.)
phase = np.arange(6)
delays = TabulatedDelays(t,8.3+.02*phase+1e-8*t[:,None],np.full((len(t),6),1e-8))
x = np.random.default_rng(1).normal(size=(2000,6))
config = dict(start_s=0.,cadence_s=.25,delays=delays,generation=2,observable=Measurement.FRACTIONAL_FREQUENCY)
native,reference = michelson_xyz_native(x,**config,workers=2),michelson_xyz(x,**config)
assert native.valid.any() and np.array_equal(native.valid,reference.valid)
error = float(np.nanmax(abs(native.xyz-reference.xyz)))
assert error<1e-11,error
print(f"Python {platform.python_version()}, {' '.join(platform.libc_ver())}, numpy {np.__version__}: "
      f"lisa-tdi {version('lisa-tdi')}, lisa-tdi-native {version('lisa-tdi-native')}, "
      f"native minus reference {error:.1e}")
