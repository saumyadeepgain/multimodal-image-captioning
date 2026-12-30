"""Parameter validation on invented caption-token sequences."""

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

    def test_valid_empty_candidate_is_scored(self):
        self.assertEqual(rouge_l([[]], [[["red"]]])[0], 0)
        self.assertEqual(cider_d([[], []], [[["red"]], [["blue"]]])[0], 0)


if __name__ == "__main__":
    unittest.main()
