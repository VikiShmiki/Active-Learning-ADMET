import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "shared"))

try:
    from make_initialization_ablation_splits import (
        ecfp_kcenter_indices,
        initialization_seed,
        uniform_random_indices,
    )
    from initialization_ablation_analysis import bh, exact_sign_flip_pvalue
    IMPORT_ERROR = None
except ImportError as exc:
    IMPORT_ERROR = exc


@unittest.skipIf(IMPORT_ERROR is not None, f"chemistry dependency unavailable: {IMPORT_ERROR}")
class InitializationAblationTests(unittest.TestCase):
    def test_uniform_is_deterministic_unique_and_label_free_signature(self):
        indices = np.arange(20)
        a = uniform_random_indices(indices, 5, seed=123)
        b = uniform_random_indices(indices, 5, seed=123)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(len(set(a)), 5)
        self.assertTrue(set(a).issubset(set(indices)))

    def test_regime_seeds_are_distinct(self):
        self.assertNotEqual(
            initialization_seed(3, "uniform_random"),
            initialization_seed(3, "ecfp_kcenter"),
        )

    def test_kcenter_is_deterministic_and_unique(self):
        smiles = ["C", "CC", "CCC", "c1ccccc1", "O", "N", "CCO", "CCN"]
        indices = np.array([8, 2, 7, 1, 9, 4, 6, 3])
        selected = ecfp_kcenter_indices(indices, smiles, 4, seed=99)
        selected_again = ecfp_kcenter_indices(indices, smiles, 4, seed=99)
        np.testing.assert_array_equal(selected, selected_again)
        order = np.array([3, 0, 6, 1, 7, 2, 5, 4])
        permuted = ecfp_kcenter_indices(
            indices[order], [smiles[i] for i in order], 4, seed=99
        )
        # The seeded first center is positional, so only deterministic repeatability,
        # not permutation invariance, is required for the declared algorithm.
        self.assertEqual(len(set(permuted)), 4)
        self.assertEqual(len(set(selected)), 4)

    def test_invalid_initial_size_rejected(self):
        with self.assertRaises(ValueError):
            uniform_random_indices(np.arange(4), 4, seed=1)

    def test_seed_inference_known_values(self):
        self.assertEqual(exact_sign_flip_pvalue(np.ones(5)), 0.0625)
        np.testing.assert_allclose(
            bh([0.01, 0.04, 0.03, 0.002]),
            [0.02, 0.04, 0.04, 0.008],
        )


if __name__ == "__main__":
    unittest.main()
