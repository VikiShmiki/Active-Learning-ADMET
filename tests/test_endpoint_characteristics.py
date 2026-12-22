"""Check that endpoint diagnostics measure neighbors apart from the anchors."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "shared"))

try:
    from endpoint_characteristics import neighbor_statistics
except ModuleNotFoundError as exc:
    if exc.name != "rdkit":
        raise
    neighbor_statistics = None


@unittest.skipIf(neighbor_statistics is None, "RDKit is unavailable")
class EndpointCharacteristicsTests(unittest.TestCase):
    def test_inter_cluster_label_differences_do_not_count_as_local(self):
        similarity = np.full((12, 12), 0.1)
        similarity[:6, :6] = 0.9
        similarity[6:, 6:] = 0.9
        np.fill_diagonal(similarity, 1.0)
        measures = neighbor_statistics(similarity, np.repeat([0.5, 9.0], 6))
        self.assertAlmostEqual(measures["mean_pairwise_distance"], 1 - (30 * 0.9 + 36 * 0.1) / 66)
        self.assertAlmostEqual(measures["median_fifth_neighbor_similarity"], 0.9)
        self.assertEqual(measures["local_rank_gap_ratio"], 0.0)

    def test_every_other_molecule_as_neighbor_recovers_global_variation(self):
        similarity = np.full((6, 6), 0.3)
        np.fill_diagonal(similarity, 1.0)
        activity = np.array([0.4, 0.4, 0.9, 1.1, 3.2, 5])
        measures = neighbor_statistics(similarity, activity)
        self.assertAlmostEqual(measures["median_fifth_neighbor_similarity"], 0.3)
        self.assertAlmostEqual(measures["local_rank_gap_ratio"], 1.0)
