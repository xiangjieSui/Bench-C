"""
Robustness evaluation metrics for VLMs under visual corruptions.

This module implements the CorruptionRobustnessEvaluator class for computing
per-sample and dataset-level robustness metrics including RAS (Robustness
Alignment Score), ECE (Expected Calibration Error), and arithmetic means.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Union

try:
    from .metrics import compute_metric_suite, compute_metrics, entropy, ece_single, normalize_probs, logits_to_probs, metric_mean
except ImportError:  # Support direct script execution.
    from metrics import compute_metric_suite, compute_metrics, entropy, ece_single, normalize_probs, logits_to_probs, metric_mean


# ---------------------------------------------------------------------------
# CorruptionRobustnessEvaluator
# ---------------------------------------------------------------------------

class CorruptionRobustnessEvaluator:
    """
    Evaluate model robustness under visual corruptions.

    Computes per-sample metrics (dAcc, dS, dC, RAS) comparing clean vs degraded
    predictions, and arithmetic dataset-level means.

    Attributes:
        orig: Probability distributions for clean inputs (N x K).
        deg: Probability distributions for degraded inputs (N x K).
        preds_orig: Predicted indices for clean inputs.
        preds_deg: Predicted indices for degraded inputs.
        labels: Ground truth indices.
        choices: Number of choices per sample (may vary).
    """

    def __init__(
        self,
        probs_or_logits_orig: np.ndarray,
        preds_orig: np.ndarray,
        probs_or_logits_deg: np.ndarray,
        preds_deg: np.ndarray,
        labels: np.ndarray,
        from_logits: bool = False,
        choices_per_sample: Optional[List[int]] = None,
    ):
        """
        Initialize the evaluator with prediction probabilities.

        Args:
            probs_or_logits_orig: Clean prediction distributions (N samples x K choices).
            preds_orig: Predicted indices for clean inputs.
            probs_or_logits_deg: Degraded prediction distributions.
            preds_deg: Predicted indices for degraded inputs.
            labels: Ground truth indices (0-based).
            from_logits: Defaults to False (probabilities). Set True for logits.
            choices_per_sample: Actual number of choices per sample (for variable-K).
                Omit only when all columns represent valid options for every row.
        """
        self.orig = np.array(probs_or_logits_orig, dtype=float)
        self.deg = np.array(probs_or_logits_deg, dtype=float)
        self.preds_orig = np.array(preds_orig, dtype=int)
        self.preds_deg = np.array(preds_deg, dtype=int)
        self.labels = np.array(labels, dtype=int)

        if self.orig.ndim != 2 or self.orig.shape != self.deg.shape:
            raise ValueError("Clean and corrupted inputs must have matching (N, K) shapes")
        self.N, self.K = self.orig.shape
        if any(v.shape != (self.N,) for v in (self.labels, self.preds_orig, self.preds_deg)):
            raise ValueError("Labels and predictions must have shape (N,)")

        # Handle variable number of choices per sample
        if choices_per_sample is None:
            self.choices = np.full((self.N,), fill_value=self.K, dtype=int)
        else:
            raw_choices = np.asarray(choices_per_sample)
            self.choices = np.asarray(choices_per_sample, dtype=int)
            if np.any(raw_choices != self.choices):
                raise ValueError("Option counts must be integers")
            if self.choices.shape != (self.N,):
                raise ValueError(
                    f"choices_per_sample length ({self.choices.shape[0]}) "
                    f"must equal N ({self.N})"
                )
            if np.any(self.choices <= 0) or np.any(self.choices > self.K):
                raise ValueError("choices_per_sample values must be in [1, K]")

        # Mask padding before normalization or softmax, including extreme padding logits.
        convert = logits_to_probs if from_logits else normalize_probs
        for values in (self.orig, self.deg):
            for i, count in enumerate(self.choices):
                values[i, :count] = convert(values[i, :count])
                values[i, count:] = 0.0

    # ------------------------------------------------------------------
    # Per-Sample Computation
    # ------------------------------------------------------------------

    def compute_per_sample(self) -> Dict[str, np.ndarray]:
        """
        Compute per-sample metrics for all N samples.

        Returns:
            Dict mapping metric name -> numpy array of length N.
        """
        dAcc_list, dS_list, dC_list, RAS_list = [], [], [], []
        top1_consistency_list, dConfidence_list = [], []
        dBrier_list, dNLL_list, JS_list = [], [], []
        abs_robustness_list, rel_robustness_list = [], []
        overconf_list, hesit_list = [], []
        S_O_list, C_O_list, C_O_deg_list = [], [], []

        for i in range(self.N):
            K_i = int(self.choices[i])
            p_clean = np.asarray(self.orig[i, :K_i], dtype=float)
            p_corrupt = np.asarray(self.deg[i, :K_i], dtype=float)
            lbl = self.labels[i]

            try:
                true_idx = int(lbl)
            except Exception:
                true_idx = -1

            if K_i < 2 or true_idx < 0 or true_idx >= K_i:
                dAcc_list.append(np.nan)
                dS_list.append(np.nan)
                dC_list.append(np.nan)
                RAS_list.append(np.nan)
                top1_consistency_list.append(np.nan)
                dConfidence_list.append(np.nan)
                dBrier_list.append(np.nan)
                dNLL_list.append(np.nan)
                JS_list.append(np.nan)
                abs_robustness_list.append(np.nan)
                rel_robustness_list.append(np.nan)
                overconf_list.append(np.nan)
                hesit_list.append(np.nan)
                S_O_list.append(np.nan)
                C_O_list.append(np.nan)
                C_O_deg_list.append(np.nan)
                continue

            # Use the full metric suite while preserving legacy keys.
            res = compute_metric_suite(p_clean, p_corrupt, true_idx)
            dAcc_list.append(res["dAcc"])
            dS_list.append(res["dS"])
            dC_list.append(res["dC"])
            RAS_list.append(res["RAS"])
            top1_consistency_list.append(res["top1_consistency"])
            dConfidence_list.append(res["dConfidence"])
            dBrier_list.append(res["dBrier"])
            dNLL_list.append(res["dNLL"])
            JS_list.append(res["JS"])
            abs_robustness_list.append(res["absolute_robustness"])
            rel_robustness_list.append(res["relative_robustness"])

            # Additional penalty components (derived from dS, dC)
            dS_val, dC_val = res["dS"], res["dC"]
            overconf_list.append(max(0.0, dC_val) * max(0.0, -dS_val))
            hesit_list.append(max(0.0, dS_val) * max(0.0, -dC_val))

            # S_O: clean normalized entropy
            S_O_list.append(entropy(p_clean, K_i))

            # C_O: per-sample ECE using ece_single
            acc_clean = 1.0 if int(np.argmax(p_clean)) == true_idx else 0.0
            acc_corrupt = 1.0 if int(np.argmax(p_corrupt)) == true_idx else 0.0
            C_O_list.append(ece_single(np.max(p_clean), acc_clean))
            C_O_deg_list.append(ece_single(np.max(p_corrupt), acc_corrupt))

        return dict(
            dAcc=np.array(dAcc_list, dtype=float),
            dS=np.array(dS_list, dtype=float),
            dC=np.array(dC_list, dtype=float),
            RAS=np.array(RAS_list, dtype=float),
            top1_consistency=np.array(top1_consistency_list, dtype=float),
            dConfidence=np.array(dConfidence_list, dtype=float),
            dBrier=np.array(dBrier_list, dtype=float),
            dNLL=np.array(dNLL_list, dtype=float),
            JS=np.array(JS_list, dtype=float),
            absolute_robustness=np.array(abs_robustness_list, dtype=float),
            relative_robustness=np.array(rel_robustness_list, dtype=float),
            overconfidence_penalty=np.array(overconf_list, dtype=float),
            hesitation_penalty=np.array(hesit_list, dtype=float),
            S_O=np.array(S_O_list, dtype=float),
            C_O=np.array(C_O_list, dtype=float),
            C_O_deg=np.array(C_O_deg_list, dtype=float),
        )

    # ------------------------------------------------------------------
    # Dataset-Level Computation
    # ------------------------------------------------------------------

    def compute_dataset_level(
        self,
        gini_scores: Optional[List[float]] = None,
        aggregation: str = "mean",
    ) -> Dict[str, Union[float, List]]:
        """
        Compute arithmetic means over valid samples.

        Args:
            gini_scores: Optional selection metadata, not evaluation weights.
            aggregation: "mean".

        Returns:
            Dict with mean_dS, mean_dC, mean_RAS and baseline metrics.
        """
        per = self.compute_per_sample()
        mean_dAcc = float(np.nanmean(per["dAcc"]))

        if aggregation != "mean":
            raise ValueError("Only arithmetic-mean aggregation is supported")

        def structural_mean(values: np.ndarray) -> float:
            return metric_mean(values)

        # Per-sample ECE using ece_single
        ece0 = structural_mean(per["C_O"])
        eced = structural_mean(per["C_O_deg"])
        dECE = eced - ece0

        mean_dS = structural_mean(per["dS"])
        mean_dC = structural_mean(per["dC"])
        mean_RAS = structural_mean(per["RAS"])
        mean_top1_consistency = float(np.nanmean(per["top1_consistency"]))
        mean_dConfidence = structural_mean(per["dConfidence"])
        mean_dBrier = structural_mean(per["dBrier"])
        mean_dNLL = structural_mean(per["dNLL"])
        mean_JS = structural_mean(per["JS"])
        absolute_robustness_score = float(np.nanmean(per["absolute_robustness"]))
        relative_robustness_score = (
            absolute_robustness_score / (absolute_robustness_score - mean_dAcc)
            if (absolute_robustness_score - mean_dAcc) > 1e-12
            else float("nan")
        )
        S_O_G = structural_mean(per["S_O"])

        return dict(
            mean_dAcc=mean_dAcc,
            mean_dS=mean_dS,
            mean_dC=mean_dC,
            mean_RAS=mean_RAS,
            mean_top1_consistency=mean_top1_consistency,
            mean_dConfidence=mean_dConfidence,
            mean_dBrier=mean_dBrier,
            mean_dNLL=mean_dNLL,
            mean_JS=mean_JS,
            absolute_robustness=absolute_robustness_score,
            relative_robustness=relative_robustness_score,
            ECE0=ece0,
            ECEd=eced,
            dECE=dECE,
            mean_S_O=S_O_G,
        )


# ---------------------------------------------------------------------------
# CLI / Test Entry Point
# ---------------------------------------------------------------------------

def main():
    """
    Test/demo for CorruptionRobustnessEvaluator.

    Demonstrates basic usage with synthetic data.
    """
    import argparse

    # Simple demo with synthetic data
    print("CorruptionRobustnessEvaluator Demo")
    print("=" * 50)

    # Create synthetic clean/corrupt probabilities
    np.random.seed(42)
    N, K = 10, 4

    # Clean: mostly correct predictions
    probs_orig = np.zeros((N, K))
    for i in range(N):
        correct = np.random.randint(K)
        probs_orig[i] = np.random.dirichlet(np.ones(K) * 0.5)
        probs_orig[i, correct] += 0.4
        probs_orig[i] /= probs_orig[i].sum()

    # Corrupt: predictions shift
    probs_deg = probs_orig.copy()
    for i in range(N):
        probs_deg[i] = np.random.dirichlet(np.ones(K) * 0.8)
        if np.random.rand() > 0.5:
            probs_deg[i] = probs_orig[i] * 0.7 + probs_deg[i] * 0.3
            probs_deg[i] /= probs_deg[i].sum()

    # Ground truth
    labels = np.array([np.argmax(probs_orig[i]) for i in range(N)])

    # Predictions
    preds_orig = np.argmax(probs_orig, axis=1)
    preds_deg = np.argmax(probs_deg, axis=1)

    # Fake Gini scores
    gini_scores = np.random.rand(N) * 0.5 + 0.25

    # Evaluate
    ev = CorruptionRobustnessEvaluator(
        probs_or_logits_orig=probs_orig,
        preds_orig=preds_orig,
        probs_or_logits_deg=probs_deg,
        preds_deg=preds_deg,
        labels=labels,
        from_logits=False,
    )

    per_sample = ev.compute_per_sample()
    dataset = ev.compute_dataset_level(gini_scores=gini_scores)

    print(f"Samples: {N}")
    print(f"\nDataset-level metrics:")
    for k, v in dataset.items():
        if isinstance(v, float):
            print(f"  {k}: {v:+.4f}")
        else:
            print(f"  {k}: {v}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test CorruptionRobustnessEvaluator")
    parser.add_argument("--demo", action="store_true", help="Run demo with synthetic data")
    args = parser.parse_args()

    if args.demo:
        main()
