"""Exercise the prospective 32-row budget decision without a GPU."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"reproduction"))
import predict_budget as p


class Forecast(unittest.TestCase):
    def setUp(self):
        # The seven best predictions are last in row order. Their realized
        # gains are +2, remaining rows have +0.72. Full mean gain is one.
        self.gains = np.tile([.72]*25 + [2.]*7, (3, 1))
        self.scores = np.tile(np.arange(32.), (3, 1))
        self.times = {k: np.full(3, 1+k/32) for k in range(1, 32)}
        self.menu = {f"{r}_{k}": np.tile([3., 5.], (3, 1))
                     for r in ("random", "entropy", "latent") for k in self.times}
        self.menu.update({r: np.tile([3., 5.], (3, 1)) for r in p.b.FIXED})
        self.menu["direct"][:] = [1., 4.]
        self.menu["mean12"][:] = [2., 3.]

    def predict(self):
        return p.predict32(self.gains, self.scores, self.menu, self.times)

    def test_mixture(self):
        result = self.predict()
        self.assertTrue(result["use_selector"])
        self.assertEqual(result["best"], 7)
        self.assertEqual(result["curve"][7]["mix"], {"direct": 25/32, "mean12": 7/32})
        self.assertAlmostEqual(result["curve"][7]["advantage"], 7/32)
        json.dumps(result, allow_nan=False)

    def test_subset_dominates(self):
        self.menu["latent_3"][:] = [1., 2.9]
        self.assertFalse(self.predict()["use_selector"])

    def test_nonmonotone_times(self):
        self.times[21][:] = 1.
        self.assertEqual(self.predict()["best"], 21)

    def test_stable_ties(self):
        self.gains[:] = 1.
        self.scores[:] = 0.
        result = self.predict()
        self.assertFalse(result["use_selector"])
        self.assertEqual(result["best"], 1)
        x = np.array([[-1., 2., 3.]])
        np.testing.assert_array_equal(p.ordered_gains(x, np.zeros_like(x)), x)

    def test_incomplete_or_infeasible(self):
        self.times[1][:] = .5
        self.assertRaises(ValueError, self.predict)
        self.times[1][:] = 1.
        self.scores[0, 0] = np.nan
        self.assertRaises(ValueError, self.predict)
        self.scores[0, 0] = 0.
        self.menu.pop("random_31")
        self.assertRaises(ValueError, self.predict)

    def test_misaligned_branches(self):
        self.gains[0] += .01
        self.assertRaises(AssertionError, self.predict)


if __name__ == "__main__":
    unittest.main()
