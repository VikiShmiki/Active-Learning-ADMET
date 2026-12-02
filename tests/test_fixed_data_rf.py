import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

try:
    from classical_baseline.run_fixed_data_rf import (
        benjamini_hochberg,
        exact_sign_flip_pvalue,
        metric_values,
        reconstruct_labeled_set,
    )
    IMPORT_ERROR = None
except ImportError as exc:  # host environments may not include RDKit
    IMPORT_ERROR = exc


@unittest.skipIf(IMPORT_ERROR is not None, f"baseline dependencies unavailable: {IMPORT_ERROR}")
class FixedDataRFTests(unittest.TestCase):
    def test_metrics(self):
        result = metric_values([0, 2], [1, 2])
        self.assertAlmostEqual(result["RMSE"], np.sqrt(0.5))
        self.assertAlmostEqual(result["MAE"], 0.5)

    def test_known_sign_flip(self):
        self.assertEqual(exact_sign_flip_pvalue(np.ones(5)), 0.0625)

    def test_known_bh(self):
        np.testing.assert_allclose(
            benjamini_hochberg([0.01, 0.04, 0.03, 0.002]),
            [0.02, 0.04, 0.04, 0.008],
        )

    def test_reconstruct_exact_labeled_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = pd.DataFrame({
                "train_pool_idx": range(6),
                "initial_labeled": [1, 1, 0, 0, 0, 0],
                "smiles": ["C"] * 6,
                "y_true": range(6),
            })
            pd.DataFrame({"pool_idx": [3, 5]}).to_csv(root / "round1_selected.csv", index=False)
            labeled, paths = reconstruct_labeled_set(train, root, final_round=1)
            self.assertEqual(labeled.train_pool_idx.tolist(), [0, 1, 3, 5])
            self.assertEqual(len(paths), 1)


if __name__ == "__main__":
    unittest.main()
