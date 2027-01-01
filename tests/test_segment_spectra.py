# SPDX-License-Identifier: GPL-3.0-only
import importlib.util
import unittest

if importlib.util.find_spec("gw_core") and importlib.util.find_spec("numpy"):
    import numpy as np
    from gw_core.contracts import FrequencyAxis, SampleAxis
    from gw_core.periodogram import expected_boxcar_from_interior_modes
    from gw_core.spectral_matrix import SpectralMatrix, welch_matrix
    from gw_core.spectral_provenance import EmpiricalSampling, SpectralProvenance, SpectrumKind
    from lisa_tdi.segment_spectra import (
        CHANNELS, OBSERVABLE, empirical_records, expected_estimate, theory_record, whitened)
else:
    np = None

META = dict(calibration_id="unit test",source_id="synthetic",source_sha256=("0"*64,))


@unittest.skipIf(np is None,"spectral extra required")
class SegmentSpectraTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.source = SampleAxis(2.,300)
        self.f = np.arange(5,40)*2/300
        a = rng.normal(size=(len(self.f),3,3))+1j*rng.normal(size=(len(self.f),3,3))
        self.factor = a*(self.f[:,None,None]*5)**-2
        self.csd = self.factor@self.factor.conj().swapaxes(1,2)

    def sampling(self,n,overlap,window,total):
        step = n-overlap
        count = 1+(total-n)//step
        return EmpiricalSampling(SampleAxis(1.,total),n,overlap,count,total-((count-1)*step+n),window,False)

    def test_boxcar_expectation_matches_the_closed_form(self):
        for n in (40,41):
            axis = SampleAxis(1.,n)
            closed = expected_boxcar_from_interior_modes(
                SpectralMatrix(FrequencyAxis(tuple(self.f)),CHANNELS,OBSERVABLE.value,self.csd),self.source,axis)
            value = expected_estimate(self.f,self.csd,source_axis=self.source,
                                      sampling=self.sampling(n,0,"boxcar",n),chunk=7)
            np.testing.assert_allclose(value,closed.values,rtol=0,atol=1e-12*abs(closed.values).max())

    def test_expectation_is_the_sum_over_all_independent_draws(self):
        """Each real unit draw goes through the GW-Core Welch estimator itself."""
        for window in ("hann","boxcar"):
            s = self.sampling(32,16,window,100)
            t = np.arange(100)
            total = 0
            for f,factor in zip(self.f,self.factor):
                for column in factor.T:
                    for unit in (1,1j):
                        x = np.sqrt(2/300)*(unit*column*np.exp(2j*np.pi*f*t)[:,None]).real
                        total = total+welch_matrix(x,s.sample_axis,CHANNELS,"strain",segment_samples=32,
                                                   overlap_samples=16,window=window).spectrum.values
            value = expected_estimate(self.f,self.csd,source_axis=self.source,sampling=s)
            np.testing.assert_allclose(value,total,rtol=0,atol=1e-12*abs(total).max())

    def test_changing_response_is_averaged_over_segments(self):
        s = self.sampling(32,16,"hann",100)
        weights = np.linspace(.5,2,s.segment_count)
        value = expected_estimate(self.f,weights[:,None,None,None]*self.csd,source_axis=self.source,sampling=s)
        fixed = expected_estimate(self.f,self.csd,source_axis=self.source,sampling=s)
        np.testing.assert_allclose(value,weights.mean()*fixed,rtol=1e-12)

    def test_records_keep_theory_and_estimates_apart(self):
        x = np.random.default_rng(4).normal(size=(256,3))
        band = (.1,.4)
        theory = theory_record(self.f,self.csd,analysis_band_hz=(float(self.f[0]),float(self.f[-1])),**META)
        single,average = empirical_records(x,SampleAxis(1.,256),segment_samples=64,analysis_band_hz=band,**META)
        kinds = [r.provenance.kind for r in (theory,single,average)]
        self.assertEqual(kinds,[SpectrumKind.MODEL,SpectrumKind.PERIODOGRAM,SpectrumKind.WELCH])
        self.assertIsNone(theory.provenance.sampling)
        self.assertEqual(single.provenance.sampling.segment_count,1)
        self.assertEqual(average.provenance.sampling.segment_count,7)
        for r in (theory,single,average):
            self.assertEqual(SpectralProvenance.from_json(r.provenance.to_json()),r.provenance)

    def test_whitening_sees_the_cross_phase(self):
        np.testing.assert_allclose(whitened(self.csd,self.csd),np.broadcast_to(np.eye(3),self.csd.shape),atol=1e-9)
        self.assertGreater(abs(whitened(self.csd.conj(),self.csd)-np.eye(3)).max(),.1)

    def test_invalid_inputs_are_refused(self):
        s = self.sampling(32,16,"hann",100)
        for f,c in ((self.f+1e-4,self.csd),(self.f[::-1],self.csd),(self.f,self.csd[1:]),
                    (self.f,np.stack([self.csd]*2)),(self.f*3,self.csd)):
            with self.assertRaises(ValueError):
                expected_estimate(f,c,source_axis=self.source,sampling=s)


if __name__=="__main__":
    unittest.main()
