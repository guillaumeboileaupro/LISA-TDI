# SPDX-License-Identifier: GPL-3.0-only
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import tempfile
import unittest

try:
    import numpy as np
    import lisa_tdi_native  # noqa: F401
except ImportError as error:
    if os.environ.get("LISA_TDI_REQUIRE_NATIVE"):
        raise
    raise unittest.SkipTest(str(error))

from lisa_tdi.michelson import Measurement
from lisa_tdi.native_retarded import michelson_xyz_native
from lisa_tdi.retarded import TabulatedDelays

PATH = Path(__file__).parents[1]/"examples"/"distributed"/"sampled_tdi.py"
spec = importlib.util.spec_from_file_location("sampled_tdi",PATH)
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)


def call(*arguments):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        example.main([str(a) for a in arguments])
    return out.getvalue()


class DistributedExample(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.run_dir = Path(folder.name)/"run"
        call("example",self.run_dir,"--samples",3000)
        self.prepare(3)

    def prepare(self,tasks):
        return call("prepare",self.run_dir,"--links",self.run_dir/"links.f64","--delays",self.run_dir/"delays.npz",
                    "--cadence-s",.25,"--tasks",tasks)

    def test_parts_make_the_single_result_and_failed_tasks_are_named(self):
        for i in (2,0):
            call("task",self.run_dir,i)
        with self.assertRaisesRegex(SystemExit,": 1$"):
            call("merge",self.run_dir)
        call("task",self.run_dir,1,"--workers",2)
        call("merge",self.run_dir)
        with np.load(self.run_dir/"delays.npz") as d:
            delays = TabulatedDelays(d["times_s"],d["light_times_s"],d["light_time_rates"])
        links = np.fromfile(self.run_dir/"links.f64").reshape(-1,6)
        whole = michelson_xyz_native(links,start_s=0.,cadence_s=.25,delays=delays,generation=2,
                                     observable=Measurement.FRACTIONAL_FREQUENCY).xyz
        self.assertTrue(np.isfinite(whole).any())
        self.assertEqual((self.run_dir/"xyz.f64").read_bytes(),whole.tobytes())
        self.assertFalse([p for p in self.run_dir.rglob(".*")])

    def test_damaged_parts_and_changed_inputs_are_rejected(self):
        for i in range(3):
            call("task",self.run_dir,i)
        self.assertIn("already complete",call("task",self.run_dir,0))
        part = self.run_dir/"parts"/"00001.f64"
        part.write_bytes(part.read_bytes()[:-8])
        with self.assertRaisesRegex(SystemExit,": 1$"):
            call("merge",self.run_dir)
        self.assertIn("rows",call("task",self.run_dir,1))
        with self.assertRaisesRegex(SystemExit,"another computation"):
            self.prepare(4)
        links = self.run_dir/"links.f64"
        data = bytearray(links.read_bytes())
        data[0] ^= 1
        links.write_bytes(data)
        with self.assertRaisesRegex(SystemExit,"links changed"):
            call("merge",self.run_dir)


if __name__=="__main__":
    unittest.main()
