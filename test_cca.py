"""CPU-only CCA checks. All signals are synthetic and all arrays are generated locally."""
import unittest
from unittest.mock import patch

import cca
import numpy as np
from scipy import fft
import run


class CCAChecks(unittest.TestCase):
    def test_acquisition_order_and_arbitrary_phase(self):
        freq = np.array([9.25,11.25,13.25,9.75,11.75,13.75,
                         10.25,12.25,14.25,10.75,12.75,14.75])
        rng = np.random.default_rng(171)
        t = np.arange(256)/256
        refs = cca.references()
        self.assertEqual(refs.shape, (12,256,6))
        for offset in run.SHIFTS:
            phase = 2*np.pi*freq[:,None,None]*(t+offset/256)
            x = sum(np.cos(h*phase+rng.uniform(0,2*np.pi,(12,8,1)))/h for h in (1,2,3))
            x += 0.2*rng.standard_normal(x.shape)
            scores = cca.canonical_scores(x,refs)
            np.testing.assert_array_equal(scores.argmax(axis=1),np.arange(12))

    def test_rank_deficient_and_constant_inputs(self):
        a = np.sin(2*np.pi*9.25*np.arange(256)/256)
        b = np.tile(a,(2,8,1))
        b[1] = 0
        rho = cca.canonical_scores(b,cca.references())
        self.assertAlmostEqual(rho[0,0],1.0,places=10)
        np.testing.assert_array_equal(rho[1],0)

    def test_agrees_with_independent_whitening_on_full_rank_inputs(self):
        # A covariance-based check on a well-conditioned synthetic example.
        rng = np.random.default_rng(8)
        x = rng.normal(size=(256,8))
        t = np.arange(256)[:,None]/256
        phase = 2*np.pi*10.25*t*np.arange(1,4)
        y = np.concatenate((np.sin(phase),np.cos(phase)),axis=-1)
        def whiten(a):
            a = a-a.mean(0)
            return np.linalg.solve(np.linalg.cholesky(a.T@a),a.T).T
        expected = np.linalg.svd(whiten(x).T@whiten(y),compute_uv=False)[0]
        actual = cca.canonical_scores(x.T[None],cca.references())[0,6]
        self.assertAlmostEqual(actual,expected,places=11)

    def test_real_pipeline_matches_all_offset_crops(self):
        rng = np.random.default_rng(621)
        raw = rng.normal(size=(180,8,1114)).astype(np.float32)
        with patch.object(run,"read_trial_tensor",return_value=raw):
            bank,labels = run.features(None,[1],"cpu",False,False)
        np.testing.assert_array_equal(cca.TRUTH,labels.numpy())
        clean = cca.filtered(raw)
        for index,offset in enumerate(run.SHIFTS):
            x = cca.windows(clean,offset)
            z = fft.rfft(x,n=874,axis=-1)[...,10:120].copy()
            z /= np.sqrt(np.mean(np.abs(z)**2,axis=(1,2),keepdims=True)+1e-10)
            np.testing.assert_allclose(z,bank[index].numpy(),rtol=2e-6,atol=2e-6)

    def test_spectral_contrast_is_scale_invariant(self):
        labels = np.arange(12)
        f = cca.HZ[:,None,None]
        t = np.arange(256)/256
        rng = np.random.default_rng(32)
        noise = rng.normal(size=(12,8,256))
        x = noise + np.cos(2*np.pi*f*t)
        score = cca.contrast_db(x,labels)
        self.assertAlmostEqual(score,cca.contrast_db(3*x,labels),places=10)
        self.assertGreater(score,cca.contrast_db(noise,labels)+5)


if __name__ == "__main__":
    unittest.main()
