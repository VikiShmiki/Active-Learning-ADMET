import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from shared.paired_analysis import (  # noqa: E402
    benjamini_hochberg,
    exact_sign_flip_pvalue,
    exact_sign_test_pvalue,
    seed_level_inference,
)


class MultipleTestingTests(unittest.TestCase):
    def test_benjamini_hochberg_known_example(self):
        pvalues = np.array([0.01, 0.04, 0.03, 0.002])
        expected = np.array([0.02, 0.04, 0.04, 0.008])
        np.testing.assert_allclose(benjamini_hochberg(pvalues), expected)

    def test_benjamini_hochberg_preserves_nan(self):
        adjusted = benjamini_hochberg([0.01, np.nan, 0.04])
        np.testing.assert_allclose(adjusted[[0, 2]], [0.02, 0.04])
        self.assertTrue(np.isnan(adjusted[1]))


class SeedLevelInferenceTests(unittest.TestCase):
    def test_exact_tests_all_positive_five_seeds(self):
        differences = np.ones(5)
        self.assertEqual(exact_sign_flip_pvalue(differences), 0.0625)
        self.assertEqual(exact_sign_test_pvalue(differences), 0.0625)

    def test_exact_tests_balanced_pair(self):
        differences = np.array([-1.0, 1.0])
        self.assertEqual(exact_sign_flip_pvalue(differences), 1.0)
        self.assertEqual(exact_sign_test_pvalue(differences), 1.0)

    def test_sign_test_excludes_zeros(self):
        self.assertEqual(exact_sign_test_pvalue([0.0, 1.0, 1.0]), 0.5)
        self.assertEqual(exact_sign_test_pvalue([0.0, 0.0]), 1.0)

    def test_constant_differences_have_degenerate_seed_bootstrap(self):
        result = seed_level_inference(
            [2.0, 2.0, 2.0],
            n_resamples=100,
            alpha=0.05,
            rng=np.random.default_rng(7),
        )
        self.assertEqual(result["n_seeds"], 3)
        self.assertEqual(result["n_seed_resamples"], 100)
        self.assertEqual(result["mean_observed_delta"], 2.0)
        self.assertEqual(result["ci_low"], 2.0)
        self.assertEqual(result["ci_high"], 2.0)


if __name__ == "__main__":
    unittest.main()
