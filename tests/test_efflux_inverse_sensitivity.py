"""Regression check around the inverse Box–Cox pole in the locked Efflux split."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "shared"))

from efflux_inverse_sensitivity import CAP, ENDPOINT, fit_inverse, forward, inverse, original_inverse


class EffluxInverseSensitivityTests(unittest.TestCase):
    def test_continuation_is_monotone_and_finite_across_the_pole(self):
        split = ROOT / "outputs_splits_similarity" / "random" / "seed3" / ENDPOINT
        initial = pd.read_csv(split / "initial_labeled.csv").y_true.to_numpy(float)
        validation = pd.read_csv(split / "validation.csv").y_true.to_numpy(float)
        fit = fit_inverse(initial, validation)
        knot, pole = fit["z_knot"], fit["z_pole"]
        self.assertLess(knot, pole)
        supported = np.concatenate([initial, validation])
        np.testing.assert_allclose(inverse(forward(supported, fit), fit), supported, atol=1e-8)

        z = np.array([knot, pole - 1e-6, pole + 1e-6])
        self.assertEqual(original_inverse(z, fit)[-1], CAP)
        y = inverse(z, fit)
        np.testing.assert_allclose(y, fit["knot"] + fit["slope"] * (z - knot))
        self.assertTrue(np.all(np.diff(y) > 0))
        self.assertLess(y[-1], CAP)
