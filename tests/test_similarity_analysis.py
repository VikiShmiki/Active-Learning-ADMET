"""Check seed pairing and regime-interaction arithmetic."""

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "shared"))

from similarity_analysis import infer_effects, paired_effects, summarize_per_seed


class SimilarityAnalysisTests(unittest.TestCase):
    def test_interaction_subtracts_within_split_al_effects(self):
        offsets = {"random": 0.0, "scaffold": 0.1, "cluster": 0.2}
        rows = []
        for mode, shift in offsets.items():
            for seed in range(10):
                for round_idx in range(11):
                    random_value = 1.0 + seed / 100 + round_idx / 1000
                    for method, effect in (("random", 0.0),
                                           ("epistemic", shift),
                                           ("coreset", -shift)):
                        rows.append({"split_mode": mode, "backend": "mc_dropout",
                                     "endpoint": "KSOL", "seed": seed, "round": round_idx,
                                     "method": method, "metric": "RMSE",
                                     "value": random_value + effect})
        summaries = summarize_per_seed(pd.DataFrame(rows))
        effects = paired_effects(summaries)
        inference = infer_effects(effects, n_boot=100, bootstrap_seed=1)
        row = inference.loc[
            (inference.split_mode == "cluster_minus_random") &
            (inference.compare_method == "epistemic") &
            (inference.summary == "final_round_10")
        ].iloc[0]
        self.assertAlmostEqual(row.mean_difference, 0.2)
        self.assertEqual(row.n_seeds, 10)


if __name__ == "__main__":
    unittest.main()
