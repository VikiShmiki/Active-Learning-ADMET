"""Choose fixed target transforms from labels available before acquisition."""

from dataclasses import replace

import numpy as np
from scipy.stats import skew

from efflux_inverse import fit_inverse, forward, inverse

SKEW_THRESHOLD = 1.0
EFFLUX_TRANSFORM = "boxcox_shift_or_identity_fallback"


def fit_prospective_target(spec, artifacts, make_transformer):
    """Fit only on the initial labels; validation sets the Efflux reporting knot."""
    meta = artifacts["metadata"]
    if meta.get("initialization_uses_target_labels") is not False:
        raise ValueError("The prospective protocol requires verified label-free initialization")
    initial = artifacts["initial_labeled"].y_true.to_numpy(dtype=float)
    if len(initial) != 200 or not np.isfinite(initial).all():
        raise ValueError("The prospective protocol requires 200 finite initial labels")

    fit_info = {"family_rule": "initial_absolute_skew_gt_1_or_efflux_boxcox",
                "fit_label_count": len(initial), "skew_threshold": SKEW_THRESHOLD}
    if spec.target_transform != EFFLUX_TRANSFORM:
        initial_skew = float(skew(initial, bias=False)) if np.ptp(initial) else 0.0
        if abs(initial_skew) > SKEW_THRESHOLD:
            family = ("yeo_johnson_bounded_0_100" if spec.label == "MBPB" else "yeo_johnson")
        else:
            family = "identity"
        spec = replace(spec, target_transform=family)
        fit_info["initial_skew"] = initial_skew

    transformer = make_transformer(spec.target_transform).fit(initial)
    if spec.target_transform == EFFLUX_TRANSFORM:
        validation = artifacts["validation"].y_true.to_numpy(dtype=float)
        fit = fit_inverse(initial, validation)
        np.testing.assert_allclose(transformer.transform(initial), forward(initial, fit), atol=1e-8)
        fit_info["efflux_point_inverse"] = fit
    if spec.target_transform != "identity":
        fit_info["power"] = float(transformer._pt.lambdas_[0])
    return spec, transformer, fit_info


def inverse_point(predictions, transformer, fit_info):
    """Apply the verified tangent only to prospective Efflux point estimates."""
    if fit_info and "efflux_point_inverse" in fit_info:
        return inverse(predictions, fit_info["efflux_point_inverse"])
    return transformer.inverse(predictions)
