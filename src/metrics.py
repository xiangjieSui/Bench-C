"""
Lightweight metrics for evaluating VLM robustness under visual corruptions.

Provides per-sample metrics:
- dAcc: Accuracy shift (clean → degraded)
- dS: Uncertainty (entropy) shift
- dC: Calibration (ECE) shift
- RAS: Robustness Alignment Score
"""

import numpy as np
from typing import Dict, List, Union

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EPS = 1e-12
"""Small constant to prevent log(0) and division by zero."""


# ---------------------------------------------------------------------------
# Core Metric Functions
# ---------------------------------------------------------------------------

def entropy(p: np.ndarray, K: int) -> float:
    """
    Compute normalized entropy H(p) / log(K).

    Args:
        p: Probability distribution array.
        K: Number of classes (for normalization).

    Returns:
        Normalized entropy value in [0, 1].
    """
    if K < 2:
        raise ValueError("Normalized entropy requires at least two valid options")
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or len(p) != K:
        raise ValueError("Entropy input must contain exactly K valid options")
    p = normalize_probs(p)
    positive = p > 0
    return float(-np.sum(p[positive] * np.log(p[positive])) / np.log(K))


def ece_single(confidence: float, accuracy: float) -> float:
    """
    Per-sample calibration error: |confidence - accuracy|.

    This is the per-sample contribution to Expected Calibration Error (ECE).
    Unlike full ECE which bins samples, this returns the raw error for a
    single sample.

    Args:
        confidence: Max predicted probability (model confidence).
        accuracy: 1.0 if correct, 0.0 otherwise.

    Returns:
        Absolute calibration error.
    """
    return abs(confidence - accuracy)


def normalize_probs(p: Union[np.ndarray, List[float]]) -> np.ndarray:
    """
    Normalize nonnegative probabilities, never logits. Invalid vectors raise.
    """
    arr = np.asarray(p, dtype=float)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Probabilities must be a nonempty finite vector")
    if np.any(arr < 0):
        raise ValueError("Negative probabilities: convert logits explicitly")
    total = float(np.sum(arr))
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Probabilities must have positive finite mass")
    return arr / total


def option_score_temperature(num_options: int) -> float:
    """Normalization temperature for the valid answer set."""
    if num_options < 1 or int(num_options) != num_options:
        raise ValueError("The number of valid options must be a positive integer")
    return 0.5 if num_options == 2 else 0.3


def logits_to_probs(logits: Union[np.ndarray, List[float]]) -> np.ndarray:
    """Normalize valid option scores using the option-count temperature."""
    arr = np.asarray(logits, dtype=float)
    if (arr.ndim != 1 or not arr.size or np.any(np.isnan(arr))
            or np.any(np.isposinf(arr)) or not np.any(np.isfinite(arr))):
        raise ValueError("Logits require at least one finite score and no NaN/+inf")
    scaled = (arr - np.max(arr)) / option_score_temperature(arr.size)
    return normalize_probs(np.exp(scaled))


def metric_mean(values) -> float:
    """Arithmetic mean over finite per-sample values."""
    values = np.asarray(values, dtype=float)
    mask = np.isfinite(values)
    return float(np.mean(values[mask])) if mask.any() else float("nan")


def _option_pair(p_clean, p_corrupt, num_options=None):
    clean, corrupt = np.asarray(p_clean, dtype=float), np.asarray(p_corrupt, dtype=float)
    if clean.ndim != 1 or clean.shape != corrupt.shape:
        raise ValueError("Clean and corrupted option vectors must have matching shapes")
    if num_options is not None:
        if not isinstance(num_options, (int, np.integer)) or not 2 <= num_options <= len(clean):
            raise ValueError("num_options must be an integer in [2, vector width]")
        clean, corrupt = clean[:num_options], corrupt[:num_options]
    if len(clean) < 2:
        raise ValueError("Metrics require at least two valid options")
    return normalize_probs(clean), normalize_probs(corrupt)


def kl_divergence(p: Union[np.ndarray, List[float]], q: Union[np.ndarray, List[float]]) -> float:
    """Compute KL(p || q) for two probability vectors."""
    p = normalize_probs(p)
    q = normalize_probs(q)
    positive = p > 0
    return float(np.sum(p[positive] * np.log(p[positive] / np.maximum(q[positive], EPS))))


def js_divergence(p: Union[np.ndarray, List[float]], q: Union[np.ndarray, List[float]]) -> float:
    """Compute Jensen-Shannon divergence for two probability vectors."""
    p = normalize_probs(p)
    q = normalize_probs(q)
    m = 0.5 * (p + q)
    return 0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m)


def brier_score(p: Union[np.ndarray, List[float]], true_idx: int) -> float:
    """Compute the multiclass Brier score for one sample."""
    p = normalize_probs(p)
    target = np.zeros_like(p, dtype=float)
    if 0 <= true_idx < len(p):
        target[true_idx] = 1.0
    return float(np.mean((p - target) ** 2))


def nll_score(p: Union[np.ndarray, List[float]], true_idx: int) -> float:
    """Compute negative log likelihood for the ground-truth option."""
    p = normalize_probs(p)
    if true_idx < 0 or true_idx >= len(p):
        return float("nan")
    return float(-np.log(max(float(p[true_idx]), EPS)))


def confidence(p: Union[np.ndarray, List[float]]) -> float:
    """Return the maximum option probability."""
    return float(np.max(normalize_probs(p)))


def top1_consistency(
    p_clean: Union[np.ndarray, List[float]],
    p_corrupt: Union[np.ndarray, List[float]],
) -> float:
    """Return 1.0 if clean and corrupted top-1 options match, otherwise 0.0."""
    return float(int(np.argmax(p_clean) == np.argmax(p_corrupt)))


def ras(dS: float, dC: float) -> float:
    """
    Robustness Alignment Score (RAS).

    A parameter-free metric combining uncertainty and calibration shifts.
    RAS = -dC - max(0, dC) * max(0, -dS) - max(0, dS) * max(0, -dC)

    Higher values indicate healthier uncertainty-calibration alignment under
    corruption. Negative values indicate degraded alignment; positive values
    can occur when calibration improves relative to the clean condition.

    Args:
        dS: Uncertainty shift (entropy difference).
        dC: Calibration shift (ECE difference).

    Returns:
        RAS score (higher = healthier alignment).
    """
    return -dC - max(0.0, dC) * max(0.0, -dS) - max(0.0, dS) * max(0.0, -dC)


def absolute_robustness(acc_corrupt: float) -> float:
    """
    Absolute robustness: corrupted-input correctness/performance.

    At the aggregate level this is the model's performance under corruption.
    The per-sample counterpart is simply corrupted-input correctness.
    """
    return float(acc_corrupt)


def relative_robustness(acc_clean: float, acc_corrupt: float) -> float:
    """
    Relative robustness: corrupted performance normalized by
    clean performance. Returns NaN when clean performance is zero.
    """
    if acc_clean <= EPS:
        return float("nan")
    return float(acc_corrupt / acc_clean)


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def compute_metrics(
    p_clean: Union[np.ndarray, List[float]],
    p_corrupt: Union[np.ndarray, List[float]],
    true_idx: int,
    num_options: int = None,
) -> Dict[str, float]:
    """
    Compute per-sample robustness metrics comparing clean vs corrupted predictions.

    Args:
        p_clean: Clean predicted probabilities, shape (K,).
        p_corrupt: Corrupted predicted probabilities, shape (K,).
        true_idx: Index of the ground-truth class (0-based).
        num_options: Actual option count when vectors have right-hand padding.
            Without this argument, vectors must contain valid options only.

    Returns:
        Dict with keys:
        - dAcc: Accuracy shift (acc_corrupt - acc_clean)
        - dS: Uncertainty shift (entropy_corrupt - entropy_clean)
        - dC: Calibration shift (ece_corrupt - ece_clean)
        - RAS: Robustness Alignment Score
    """
    p_clean, p_corrupt = _option_pair(p_clean, p_corrupt, num_options)
    K = len(p_clean)
    if not 0 <= true_idx < K:
        raise ValueError("Ground-truth index is outside the valid options")

    # Accuracy shift
    acc_clean = 1.0 if np.argmax(p_clean) == true_idx else 0.0
    acc_corrupt = 1.0 if np.argmax(p_corrupt) == true_idx else 0.0
    dAcc = acc_corrupt - acc_clean

    # Uncertainty shift
    dS = entropy(p_corrupt, K) - entropy(p_clean, K)

    # Calibration shift
    conf_clean = np.max(p_clean)
    conf_corrupt = np.max(p_corrupt)
    dC = ece_single(conf_corrupt, acc_corrupt) - ece_single(conf_clean, acc_clean)

    # RAS score
    ras_score = ras(dS, dC)

    return dict(dAcc=dAcc, dS=dS, dC=dC, RAS=ras_score)


def compute_metric_suite(
    p_clean: Union[np.ndarray, List[float]],
    p_corrupt: Union[np.ndarray, List[float]],
    true_idx: int,
    num_options: int = None,
) -> Dict[str, float]:
    """
    Compute RAS and common robustness/calibration baselines, including
    per-sample absolute/relative robustness terms.
    """
    p_clean, p_corrupt = _option_pair(p_clean, p_corrupt, num_options)
    K = len(p_clean)

    base = compute_metrics(p_clean, p_corrupt, true_idx)

    pred_clean = int(np.argmax(p_clean))
    pred_corrupt = int(np.argmax(p_corrupt))
    acc_clean = float(pred_clean == true_idx)
    acc_corrupt = float(pred_corrupt == true_idx)

    conf_clean = confidence(p_clean)
    conf_corrupt = confidence(p_corrupt)
    ent_clean = entropy(p_clean, K)
    ent_corrupt = entropy(p_corrupt, K)
    brier_clean = brier_score(p_clean, true_idx)
    brier_corrupt = brier_score(p_corrupt, true_idx)
    nll_clean = nll_score(p_clean, true_idx)
    nll_corrupt = nll_score(p_corrupt, true_idx)

    base.update(dict(
        acc_clean=acc_clean,
        acc_corrupt=acc_corrupt,
        top1_consistency=top1_consistency(p_clean, p_corrupt),
        confidence_clean=conf_clean,
        confidence_corrupt=conf_corrupt,
        dConfidence=conf_corrupt - conf_clean,
        entropy_clean=ent_clean,
        entropy_corrupt=ent_corrupt,
        brier_clean=brier_clean,
        brier_corrupt=brier_corrupt,
        dBrier=brier_corrupt - brier_clean,
        nll_clean=nll_clean,
        nll_corrupt=nll_corrupt,
        dNLL=nll_corrupt - nll_clean,
        KL_clean_to_corrupt=kl_divergence(p_clean, p_corrupt),
        KL_corrupt_to_clean=kl_divergence(p_corrupt, p_clean),
        JS=js_divergence(p_clean, p_corrupt),
        absolute_robustness=absolute_robustness(acc_corrupt),
        relative_robustness=relative_robustness(acc_clean, acc_corrupt),
    ))
    return base


# ---------------------------------------------------------------------------
# CLI Example
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    p_clean   = np.array([0.9, 0.05, 0.03, 0.02])
    p_corrupt = np.array([0.4, 0.3, 0.2, 0.1])
    true_idx  = 0

    res = compute_metrics(p_clean, p_corrupt, true_idx)
    print("Per-sample robustness metrics:")
    for key, val in res.items():
        print(f"  {key}: {val:+.4f}")
