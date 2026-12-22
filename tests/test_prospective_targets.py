"""Regression tests for the prospective target protocol."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "shared"))

from final_protocol import EndpointSpec
from prospective_targets import fit_prospective_target


class FitSpy:
    def __init__(self, family):
        self.family = family

    def fit(self, values):
        self.values = values.copy()
        self._pt = type("PowerFit", (), {"lambdas_": [0.4]})()
        return self


class ProspectiveTargetsTests(unittest.TestCase):
    def test_fitting_reads_initial_labels_only(self):
        values = np.r_[np.zeros(150), np.arange(1, 51, dtype=float) ** 3]
        spec = EndpointSpec("MBPB", "legacy.py", target_transform="identity")
        artifacts = {"metadata": {"initialization_uses_target_labels": False},
                     "initial_labeled": pd.DataFrame({"y_true": values})}
        selected, fit, info = fit_prospective_target(spec, artifacts, FitSpy)
        self.assertEqual(selected.target_transform, "yeo_johnson_bounded_0_100")
        self.assertEqual(info["fit_label_count"], 200)
        np.testing.assert_array_equal(fit.values, values)

    def test_symmetric_initial_labels_use_identity(self):
        spec = EndpointSpec("HLM CLint", "legacy.py", target_transform="yeo_johnson")
        artifacts = {"metadata": {"initialization_uses_target_labels": False},
                     "initial_labeled": pd.DataFrame({"y_true": np.arange(200, dtype=float)})}
        selected, _, _ = fit_prospective_target(spec, artifacts, FitSpy)
        self.assertEqual(selected.target_transform, "identity")

    def test_target_informed_initialization_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "label-free initialization"):
            fit_prospective_target(EndpointSpec("LogD", "legacy.py"),
                                   {"metadata": {"initialization_uses_target_labels": True}}, FitSpy)
