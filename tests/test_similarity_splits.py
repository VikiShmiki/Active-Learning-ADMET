"""Regression checks for label-free similarity-study partitions."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "shared"))

try:
    from final_protocol import EndpointSpec
    from shared_splits import bemis_murcko_groups, make_split_tables
    import rdkit  # noqa: F401
    IMPORT_ERROR = None
except ImportError as exc:
    IMPORT_ERROR = exc


@unittest.skipIf(IMPORT_ERROR is not None, f"chemistry dependency unavailable: {IMPORT_ERROR}")
class SimilaritySplitTests(unittest.TestCase):
    def test_scaffold_groups_keep_analogs_together_and_acyclic_distinct(self):
        groups, keys = bemis_murcko_groups(["Cc1ccccc1", "Oc1ccccc1", "c1ccncc1", "CCO", "CCN"])
        self.assertEqual(groups[0], groups[1])
        self.assertNotEqual(groups[0], groups[2])
        self.assertNotEqual(groups[3], groups[4])
        self.assertTrue(keys[3].startswith("acyclic:"))

    def test_random_partition_and_uniform_initialization_ignore_labels(self):
        smiles = ["C" * i for i in range(1, 35)]
        frame = pd.DataFrame({"SMILES": smiles, "Mock": np.arange(len(smiles), dtype=float)})
        spec = EndpointSpec("Mock", "mock.py", initial_size=5)
        one = make_split_tables(frame, spec, 3, split_mode="random",
                                initialization_strategy="uniform_random")
        frame["Mock"] = frame["Mock"].iloc[::-1].to_numpy()
        two = make_split_tables(frame, spec, 3, split_mode="random",
                                initialization_strategy="uniform_random")
        for part in ("train_pool", "validation", "test", "initial_labeled"):
            self.assertEqual(one[part].source_idx.tolist(), two[part].source_idx.tolist())
        self.assertFalse(one["metadata"]["partition_uses_target_labels"])
        self.assertFalse(one["metadata"]["initialization_uses_target_labels"])

    def test_scaffold_partition_has_no_shared_scaffolds(self):
        smiles = [f"C{'C' * i}c1ccccc1" for i in range(4)] + [
            "c1ccncc1", "c1ccoc1", "c1ccsc1", "c1nccs1", "c1cnccn1", "c1cc2ccccc2cc1",
            "C1CCCCC1", "C1CCCC1", "C1CCCCCCC1", "C1CCNCC1", "C1CCOCC1", "C1CCSCC1",
            "CCO", "CCN", "CCCC", "CCCN",
        ]
        frame = pd.DataFrame({"SMILES": smiles, "Mock": np.arange(len(smiles), dtype=float)})
        spec = EndpointSpec("Mock", "mock.py", initial_size=2)
        tables = make_split_tables(frame, spec, 7, split_mode="scaffold",
                                   initialization_strategy="uniform_random")
        frame["Mock"] = frame["Mock"].iloc[::-1].to_numpy()
        relabeled = make_split_tables(frame, spec, 7, split_mode="scaffold",
                                      initialization_strategy="uniform_random")
        groups = []
        for name in ("train_pool", "validation", "test"):
            self.assertEqual(tables[name].source_idx.tolist(), relabeled[name].source_idx.tolist())
            _, keys = bemis_murcko_groups(tables[name].smiles.tolist())
            groups.append(set(keys))
        self.assertFalse(groups[0] & groups[1])
        self.assertFalse(groups[0] & groups[2])
        self.assertFalse(groups[1] & groups[2])


if __name__ == "__main__":
    unittest.main()
