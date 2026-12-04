"""Independent formula, alignment and grouped-bootstrap checks for the local scorer."""
import unittest

import numpy as np
import pandas as pd

from local_score import TARGETS, align, array_score, evaluate, paired_bootstrap
from official_metric import score


class LocalScoreTests(unittest.TestCase):
    def setUp(self):
        self.truth = pd.DataFrame(dict(image_id=["a", "b", "c"], pa_deg=[10., 20., 30.],
                                       fl_mm=[60., 80., 100.], mt_mm=[15., 20., 25.], group_id=["x", "x", "y"]))

    def test_one_tolerance_error_has_known_score(self):
        pred = self.truth.copy()
        pred[TARGETS] += np.array([6., 12., 3.])
        self.assertAlmostEqual(score(self.truth, pred, "image_id"), 1 + 1e-6 + 1e-9, places=12)

    def test_official_equivalence_across_distributions(self):
        rng = np.random.default_rng(71)
        for n in [1, 2, 17, 100]:
            y = rng.uniform(5, 100, size=(n, 3))
            p = y + rng.normal(size=(n, 3)) * [2, 10, 3]
            a, b = [pd.DataFrame(v, columns=TARGETS).assign(image_id=np.arange(n)) for v in (y, p)]
            self.assertAlmostEqual(score(a, b, "image_id"), array_score(y, p), places=12)

    def test_row_order_invariance(self):
        value = evaluate(self.truth, self.truth.sample(frac=1, random_state=14))
        self.assertEqual(value["local_umud_score"], 0)

    def test_invalid_inputs_rejected(self):
        cases = [self.truth.iloc[:-1], pd.concat([self.truth, self.truth.iloc[:1]]),
                 self.truth.assign(pa_deg=[np.nan, 2., 3.]), self.truth.assign(image_id=["a", "b", "z"])]
        for pred in cases:
            with self.subTest(rows=len(pred)), self.assertRaises(ValueError):
                align(self.truth, pred)

    def test_group_resampling_identical_comparison_is_zero(self):
        y = self.truth[TARGETS].to_numpy()
        result = paired_bootstrap(y, y + 1, y + 1, self.truth.group_id.to_numpy(), resamples=100)
        self.assertEqual(result["groups"], 2)
        self.assertEqual(result["interval95"], [0, 0])


if __name__ == "__main__":
    unittest.main()
