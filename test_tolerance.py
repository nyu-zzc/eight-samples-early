"""Analytic checks for the timing-spread diagnostic. No data or checkpoints required."""
import math
import unittest

import numpy as np

import run
import tolerance as t


class ToleranceTests(unittest.TestCase):
    def test_rounded_gaussian(self):
        np.testing.assert_array_equal(t.probabilities(0), np.arange(-16, 17) == 0)
        for sigma in t.SIGMAS_MS[1:]:
            p = t.probabilities(sigma)
            self.assertEqual(len(p), 33)
            self.assertTrue((p >= 0).all())
            np.testing.assert_array_equal(p, p[::-1])
            self.assertAlmostEqual(p.sum(), 1)
            q = 3.90625 / (math.sqrt(2) * sigma)
            self.assertAlmostEqual(p[16], math.erf(0.5 * q))
            self.assertAlmostEqual(p[0] + p[-1], math.erfc(15.5 * q))

    def test_weighted_accuracy_and_pairing(self):
        # Both arms match at nominal timing. Only augmented trials benefit at ±16.
        rows = [dict(arm=a, seed=k, subject=s, offset=d,
                     accuracy=0.1 + i / 10 + (s - 7) / 10 + 0.2*(a == "complex_aug" and abs(d) == 16))
                for a in t.ARMS for i, k in enumerate(run.SEEDS)
                for s in t.SUBJECTS for d in t.OFFSETS]
        summary, _, individual = t.integrate(rows[::-1])
        self.assertEqual(len(individual), 9 * 4 * 3)
        for r in summary:
            self.assertAlmostEqual(r["complex"], 0.35)
            self.assertAlmostEqual(r["subject_9_complex_aug"], 0.4 + 0.2*r["p_edge"])
            self.assertAlmostEqual(r["delta_pp"], 20*r["p_edge"])
        with self.assertRaises(ValueError):
            t.integrate(rows[:-1] + rows[:1])


if __name__ == "__main__":
    unittest.main()
