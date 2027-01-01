# SPDX-License-Identifier: GPL-3.0-only
"""Physical constants come from one pinned GW-Constants catalog."""
import ast
from decimal import Decimal
import importlib.util
from pathlib import Path
import os
import re
import unittest

import numpy as np

import gw_constants

ROOT = Path(__file__).resolve().parents[1]
CATALOG = {"C_M_S":"299792458","G_M3_KG_S2":"6.67430e-11","AU_M":"149597870700",
           "MPC_M":"3.085677581491367e22","LISA_NOMINAL_ARM_M":"2.5e9",
           "LISA_NOMINAL_LASER_WAVELENGTH_M":"1064e-9"}
NUMBER = re.compile(r"(?<![\w.])\d[\d_]*(?:\.\d*)?(?:[eE][+-]?\d+)?")
NATIVE = importlib.util.find_spec("lisa_tdi_native") is not None


def copies(values):
    """Catalog constants written out again, even rounded to 0.1 %."""
    return sorted({name for name,text in CATALOG.items() for v in values if abs(v/float(text)-1)<1e-3})


def python_literals(text):
    return [float(n.value) for n in ast.walk(ast.parse(text))
            if isinstance(n,ast.Constant) and type(n.value) in (int,float)]


def rust_literals(text):
    """Production part only: unit tests may use independent values."""
    code = re.sub(r"//[^\n]*","",text.split("#[cfg(test)]")[0])
    return [float(x.replace("_","")) for x in NUMBER.findall(code)]


class ConstantsTests(unittest.TestCase):
    def test_catalog_values_and_binary64(self):
        for name,text in CATALOG.items():
            self.assertEqual(getattr(gw_constants,name),float(Decimal(text)),name)

    def test_one_catalog_revision_everywhere(self):
        found = {}
        for path in [ROOT/"pyproject.toml",ROOT/"native/rust/Cargo.toml",*ROOT.glob("requirements*.txt")]:
            for line in path.read_text().splitlines():
                if "GW-Constants.git" in line:
                    found[path.name] = re.search(r"[0-9a-f]{40}",line).group()
        self.assertTrue({"pyproject.toml","Cargo.toml"}<=set(found))
        self.assertEqual(len(set(found.values())),1,found)

    def test_no_catalog_value_is_written_again(self):
        python = [*(ROOT/"src").rglob("*.py"),*(ROOT/"scripts").glob("*.py")]
        rust = [*(ROOT/"native/rust/src").glob("*.rs"),*(ROOT/"native/python/src").glob("*.rs")]
        self.assertGreater(len(python),40)
        self.assertGreater(len(rust),8)
        for paths,read in ((python,python_literals),(rust,rust_literals)):
            total = 0
            for path in paths:
                values = read(path.read_text())
                total += len(values)
                self.assertEqual(copies(values),[],str(path))
            self.assertGreater(total,100)

    def test_the_scan_finds_a_copy(self):
        self.assertEqual(copies(python_literals("x = 3*2.998e8")),["C_M_S"])
        self.assertEqual(copies(rust_literals("let c=299_792_458.0; // 2.5e9\n#[cfg(test)] 2.5e9")),["C_M_S"])

    @unittest.skipUnless(NATIVE or os.environ.get("LISA_TDI_REQUIRE_NATIVE")=="1","native extension required")
    def test_native_kernel_uses_the_same_speed_of_light(self):
        from lisa_tdi.native_broadband import NativeGeometry
        t = np.array([-200.,-100.,0.,100.,200.])
        c = gw_constants.C_M_S
        states = [(t,np.tile([x*c,0.,0.],(5,1)),np.zeros((5,3))) for x in (0.,8.,16.)]
        # A separation of 8 c is exact in binary64, so the light time is too.
        tau,rate = NativeGeometry(states).at("12",np.array([0.]))
        self.assertEqual(tau[0],8.)
        self.assertEqual(rate[0],0.)


if __name__=="__main__":
    unittest.main()
