# SPDX-License-Identifier: GPL-3.0-only
from pathlib import Path
import tempfile
import hashlib
import unittest

import numpy as np

from lisa_tdi.ephemeris import HermiteOrbit, GeometricDelays, read_esa_oem, C_M_S


class TestEphemeris(unittest.TestCase):
    def test_degree_seven_position_velocity(self):
        t = np.array([-3.,-1.,2.,3.,5.,8.])
        def pos(q):
            return np.column_stack((q**7+2*q**3,q**4-3*q,2-q**6))
        def vel(q):
            return np.column_stack((7*q**6+6*q*q,4*q**3-3,-6*q**5))
        orbit = HermiteOrbit(t,pos(t),vel(t))
        q = np.linspace(-3.,8.,137)
        p,v = orbit.state(q)
        np.testing.assert_allclose(p,pos(q),rtol=1e-10,atol=2e-8)
        np.testing.assert_allclose(v,vel(q),rtol=1e-10,atol=2e-8)
        with self.assertRaises(ValueError):
            orbit.state(np.array([9.]))

    def test_retarded_light_cone_and_rate(self):
        t = np.linspace(-100.,100.,8)
        speed = 12000.
        distance = 2.5e9
        # Sender 1 moves along the light direction; receiver 2 is stationary.
        p = np.zeros((len(t),3))
        v = p.copy()
        p[:,0] = speed*t
        v[:,0] = speed
        one = HermiteOrbit(t,p,v)
        p2 = np.zeros_like(p)
        p2[:,0] = distance
        two = HermiteOrbit(t,p2,np.zeros_like(v))
        model = GeometricDelays((one,two,two))
        q = np.array([0.,10.,20.])
        delay,rate = model.at("12",q)
        np.testing.assert_allclose(delay,(distance-speed*q)/(C_M_S-speed),rtol=1e-13)
        np.testing.assert_allclose(rate,-speed/(C_M_S-speed),rtol=1e-13)
        rev,_ = model.at("21",q)
        self.assertGreater(abs(delay[0]-rev[0]),1e-4)

    def test_oem_unit_conversion_and_identity(self):
        head = """META_START
CENTER_NAME = SUN
REF_FRAME = EME2000
TIME_SYSTEM = TCB
INTERPOLATION = HERMITE
INTERPOLATION_DEGREE = 7
META_STOP
"""
        data = "\n".join(f"2038-01-01T00:00:0{i}.000000 {i} 2 3 1 0 0 0 0 0" for i in range(4))
        raw = (head+data).encode("ascii")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"orbit.oem"
            path.write_bytes(raw)
            orbit = read_esa_oem(path,epoch_tcb="2038-01-01T00:00:00",
                                 expected_sha256=hashlib.sha256(raw).hexdigest())
            p,v = orbit.state(np.array([1.5]))
            np.testing.assert_allclose(p,[[1500.,2000.,3000.]],atol=1e-10)
            np.testing.assert_allclose(v,[[1000.,0.,0.]],atol=1e-10)
            with self.assertRaises(ValueError):
                read_esa_oem(path,epoch_tcb="2038-01-01T00:00:00",expected_sha256="wrong")
