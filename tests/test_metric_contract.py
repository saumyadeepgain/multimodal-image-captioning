"""Parameter validation on invented caption-token sequences."""

import math
import unittest

from src.metrics import cider_d, rouge_l


class MetricContractTests(unittest.TestCase):
    def test_invalid_cider_parameters(self):
        hypotheses = [["red", "circle"], ["blue", "square"]]
        references = [[["red", "circle"]], [["blue", "square"]]]
        for value in (0, -1, True, 0.5):
            with self.assertRaises(ValueError):
                cider_d(hypotheses, references, n_max=value)
        for value in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                cider_d(hypotheses, references, sigma=value)

    def test_invalid_rouge_parameter(self):
        for value in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                rouge_l([["red"]], [[["red"]]], beta=value)

    def test_extreme_finite_parameters_are_stable(self):
        hyp = [["red", "circle"], ["blue", "square"]]
        ref = [[["red", "circle", "shape"]], [["blue"]]]
        for sigma in (5e-324, 1e-200, 1e200, 1e308):
            score, per_image = cider_d(hyp, ref, sigma=sigma)
            self.assertTrue(all(math.isfinite(x) for x in (score, *per_image)))
        for beta in (5e-324, 1e-200, 1e200, 1e308):
            score, per_image = rouge_l(hyp, ref, beta=beta)
            self.assertTrue(all(math.isfinite(x) and 0 <= x <= 1 for x in (score, *per_image)))
        self.assertAlmostEqual(rouge_l([["a", "b"]], [[["a", "b", "c"]]], beta=1e200)[0], 2 / 3)
        self.assertAlmostEqual(rouge_l([["a", "b"]], [[["a", "b", "c"]]], beta=1e-200)[0], 1.0)

    def test_valid_empty_candidate_is_scored(self):
        self.assertEqual(rouge_l([[]], [[["red"]]])[0], 0)
        self.assertEqual(cider_d([[], []], [[["red"]], [["blue"]]])[0], 0)


if __name__ == "__main__":
    unittest.main()
