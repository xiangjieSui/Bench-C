import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from metrics import (  # noqa: E402
    brier_score,
    compute_metrics,
    compute_metric_suite,
    js_divergence,
    kl_divergence,
    nll_score,
    relative_robustness,
)


def test_distribution_shift_metrics_are_finite_and_ordered():
    p_clean = np.array([0.8, 0.1, 0.05, 0.05])
    p_corrupt = np.array([0.4, 0.3, 0.1, 0.1])

    assert kl_divergence(p_clean, p_clean) == 0.0
    assert js_divergence(p_clean, p_clean) == 0.0
    assert kl_divergence(p_clean, p_corrupt) > 0.0
    assert js_divergence(p_clean, p_corrupt) > 0.0


def test_brier_and_nll_scores():
    p = np.array([0.7, 0.2, 0.1])

    assert math.isclose(brier_score(p, 0), ((0.7 - 1) ** 2 + 0.2 ** 2 + 0.1 ** 2) / 3)
    assert math.isclose(nll_score(p, 0), -math.log(0.7))


def test_metric_suite_contains_absolute_relative_robustness_scores():
    p_clean = np.array([0.9, 0.05, 0.03, 0.02])
    p_corrupt = np.array([0.2, 0.6, 0.1, 0.1])

    metrics = compute_metric_suite(p_clean, p_corrupt, true_idx=0)

    assert metrics["acc_clean"] == 1.0
    assert metrics["acc_corrupt"] == 0.0
    assert metrics["dAcc"] == -1.0
    assert metrics["absolute_robustness"] == 0.0
    assert metrics["relative_robustness"] == 0.0
    assert metrics["top1_consistency"] == 0.0
    assert "RAS" in metrics
    assert "JS" in metrics


def test_relative_robustness_handles_zero_clean_accuracy():
    assert math.isnan(relative_robustness(0.0, 0.0))
    assert relative_robustness(0.5, 0.25) == 0.5


def test_metrics_normalize_score_vectors_consistently():
    p_clean = np.array([9.0, 1.0, 0.5, 0.5])
    p_corrupt = np.array([2.0, 6.0, 1.0, 1.0])
    p_clean_norm = p_clean / p_clean.sum()
    p_corrupt_norm = p_corrupt / p_corrupt.sum()

    raw = compute_metrics(p_clean, p_corrupt, true_idx=0)
    normalized = compute_metrics(p_clean_norm, p_corrupt_norm, true_idx=0)
    suite = compute_metric_suite(p_clean, p_corrupt, true_idx=0)

    for key in ["dAcc", "dS", "dC", "RAS"]:
        assert math.isclose(raw[key], normalized[key])
        assert math.isclose(raw[key], suite[key])
