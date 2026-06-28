"""
Statistical significance utilities for robustness tables.

The script consumes a CSV with a ``model`` column and one or more numeric
metric columns. It writes bootstrap confidence intervals for model-level means,
pairwise bootstrap/permutation comparisons between models, and a diagnostic
summary. It is designed for per-distortion/per-severity metric rows, but also
works on model summaries with the limitation that each model has only one row.
"""

import argparse
import csv
import json
import math
import os
from itertools import combinations
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


DEFAULT_METRICS = [
    "mean_RAS",
    "dAccuracy",
    "mean_top1_consistency",
    "mean_JS",
    "mean_dBrier",
    "mean_dNLL",
    "dECE",
    "absolute_robustness",
    "relative_robustness",
]


def _read_csv(path: str) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _numeric_values(rows: Sequence[Dict[str, str]], metric: str) -> np.ndarray:
    vals = []
    for row in rows:
        try:
            val = float(row.get(metric, "nan"))
        except (TypeError, ValueError):
            val = float("nan")
        if not math.isnan(val):
            vals.append(val)
    return np.array(vals, dtype=float)


def infer_metrics(rows: Sequence[Dict[str, str]], requested: Sequence[str] = ()) -> List[str]:
    if requested:
        return [metric for metric in requested if any(metric in row for row in rows)]
    if not rows:
        return []
    metrics = []
    for metric in DEFAULT_METRICS:
        vals = _numeric_values(rows, metric)
        if len(vals) > 0:
            metrics.append(metric)
    if metrics:
        return metrics
    excluded = {"model", "distortion", "severity", "dataset", "corruption", "corruption_family", "task", "dimension"}
    for col in rows[0]:
        if col in excluded:
            continue
        if len(_numeric_values(rows, col)) > 0:
            metrics.append(col)
    return metrics


def group_by_model(rows: Sequence[Dict[str, str]]) -> Dict[str, List[Dict[str, str]]]:
    groups: Dict[str, List[Dict[str, str]]] = {}
    for row in rows:
        model = str(row.get("model", "")).strip()
        if not model:
            continue
        groups.setdefault(model, []).append(row)
    return groups


def bootstrap_mean_ci(values: np.ndarray, rng: np.random.Generator, n_boot: int, alpha: float) -> Tuple[float, float, float]:
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(np.mean(values))
    if len(values) == 1 or n_boot <= 0:
        return mean, mean, mean
    samples = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    lo = float(np.quantile(samples, alpha / 2.0))
    hi = float(np.quantile(samples, 1.0 - alpha / 2.0))
    return mean, lo, hi


def bootstrap_diff_ci(
    left: np.ndarray,
    right: np.ndarray,
    rng: np.random.Generator,
    n_boot: int,
    alpha: float,
) -> Tuple[float, float, float]:
    if len(left) == 0 or len(right) == 0:
        return float("nan"), float("nan"), float("nan")
    diff = float(np.mean(left) - np.mean(right))
    if len(left) == 1 or len(right) == 1 or n_boot <= 0:
        return diff, diff, diff
    left_samples = rng.choice(left, size=(n_boot, len(left)), replace=True).mean(axis=1)
    right_samples = rng.choice(right, size=(n_boot, len(right)), replace=True).mean(axis=1)
    diffs = left_samples - right_samples
    lo = float(np.quantile(diffs, alpha / 2.0))
    hi = float(np.quantile(diffs, 1.0 - alpha / 2.0))
    return diff, lo, hi


def permutation_p_value(
    left: np.ndarray,
    right: np.ndarray,
    rng: np.random.Generator,
    n_perm: int,
) -> float:
    if len(left) == 0 or len(right) == 0:
        return float("nan")
    observed = abs(float(np.mean(left) - np.mean(right)))
    pooled = np.concatenate([left, right])
    n_left = len(left)
    if len(pooled) <= 2 or n_perm <= 0:
        return float("nan")
    extreme = 0
    for _ in range(n_perm):
        shuffled = rng.permutation(pooled)
        diff = abs(float(np.mean(shuffled[:n_left]) - np.mean(shuffled[n_left:])))
        if diff >= observed - 1e-12:
            extreme += 1
    return float((extreme + 1) / (n_perm + 1))


def model_confidence_rows(
    groups: Dict[str, List[Dict[str, str]]],
    metrics: Sequence[str],
    rng: np.random.Generator,
    n_boot: int,
    alpha: float,
) -> List[Dict[str, object]]:
    rows = []
    for model, model_rows in sorted(groups.items()):
        for metric in metrics:
            vals = _numeric_values(model_rows, metric)
            mean, lo, hi = bootstrap_mean_ci(vals, rng, n_boot, alpha)
            rows.append({
                "model": model,
                "metric": metric,
                "n": int(len(vals)),
                "mean": mean,
                "ci_low": lo,
                "ci_high": hi,
            })
    return rows


def pairwise_rows(
    groups: Dict[str, List[Dict[str, str]]],
    metrics: Sequence[str],
    rng: np.random.Generator,
    n_boot: int,
    n_perm: int,
    alpha: float,
) -> List[Dict[str, object]]:
    rows = []
    for left_model, right_model in combinations(sorted(groups), 2):
        for metric in metrics:
            left = _numeric_values(groups[left_model], metric)
            right = _numeric_values(groups[right_model], metric)
            diff, lo, hi = bootstrap_diff_ci(left, right, rng, n_boot, alpha)
            p = permutation_p_value(left, right, rng, n_perm)
            rows.append({
                "model_a": left_model,
                "model_b": right_model,
                "left_model": left_model,
                "right_model": right_model,
                "metric": metric,
                "left_n": int(len(left)),
                "right_n": int(len(right)),
                "mean_diff_left_minus_right": diff,
                "ci_low": lo,
                "ci_high": hi,
                "p_value": p,
                "permutation_p": p,
                "significant_at_0.05": bool(not math.isnan(lo) and not math.isnan(hi) and (hi < 0.0 or lo > 0.0)),
            })
    return rows


def write_csv(path: str, rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        with open(path, "w", encoding="utf-8") as f:
            f.write("")
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value: object) -> str:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return "nan"
    if math.isnan(val):
        return "nan"
    return f"{val:.4f}"


def render_summary(ci_rows: Sequence[Dict[str, object]], diff_rows: Sequence[Dict[str, object]], metadata: Dict[str, object]) -> str:
    overview = metadata.get("significance_overview", {})
    lines = [
        "# Statistical Significance Summary",
        "",
        "## Setup",
        "",
        f"- Input: `{metadata.get('input_csv')}`",
        f"- Metrics: {', '.join(metadata.get('metrics', []))}",
        f"- Bootstrap samples: {metadata.get('n_boot')}",
        f"- Permutations: {metadata.get('n_perm')}",
        f"- Alpha: {metadata.get('alpha')}",
        "",
        "## Significance Overview",
        "",
        "| Metric | Pairwise Tests | Significant Pairs |",
        "|---|---:|---:|",
    ]
    if overview:
        for metric in sorted(overview):
            item = overview[metric]
            lines.append(f"| {metric} | {item.get('pairwise_tests', 0)} | {item.get('significant_pairs', 0)} |")
    else:
        lines.append("| - | - | - |")

    lines.extend([
        "",
        "## Model Mean Confidence Intervals",
        "",
        "| Model | Metric | N | Mean | CI Low | CI High |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for row in ci_rows:
        lines.append(
            f"| {row['model']} | {row['metric']} | {row['n']} | {_fmt(row['mean'])} | "
            f"{_fmt(row['ci_low'])} | {_fmt(row['ci_high'])} |"
        )

    lines.extend([
        "",
        "## Pairwise Model Differences",
        "",
        "| Left | Right | Metric | Diff | CI Low | CI High | p | Significant |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ])
    shown = sorted(
        diff_rows,
        key=lambda row: (
            str(row["metric"]),
            1.0 if math.isnan(float(row["permutation_p"])) else float(row["permutation_p"]),
        ),
    )[:30]
    for row in shown:
        lines.append(
            f"| {row['left_model']} | {row['right_model']} | {row['metric']} | "
            f"{_fmt(row['mean_diff_left_minus_right'])} | {_fmt(row['ci_low'])} | "
            f"{_fmt(row['ci_high'])} | {_fmt(row['permutation_p'])} | {row['significant_at_0.05']} |"
        )

    lines.extend([
        "",
        "## Manuscript Interpretation",
        "",
        "Use confidence intervals and pairwise tests to avoid unsupported ranking claims. "
        "When each model has only one summary row, intervals collapse to the point estimate; report that limitation and prefer per-distortion/per-severity rows for significance analysis.",
    ])
    return "\n".join(lines)


def significance_overview(diff_rows: Sequence[Dict[str, object]]) -> Dict[str, Dict[str, int]]:
    overview: Dict[str, Dict[str, int]] = {}
    for row in diff_rows:
        metric = str(row.get("metric", ""))
        if metric not in overview:
            overview[metric] = {"pairwise_tests": 0, "significant_pairs": 0}
        overview[metric]["pairwise_tests"] += 1
        if row.get("significant_at_0.05") is True:
            overview[metric]["significant_pairs"] += 1
    return overview


def run_significance(
    input_csv: str,
    output_dir: str,
    metrics: Sequence[str] = (),
    n_boot: int = 2000,
    n_perm: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Dict[str, object]:
    rows = _read_csv(input_csv)
    if not rows:
        raise ValueError("input CSV is empty")
    if "model" not in rows[0]:
        raise ValueError("input CSV must contain a model column")
    metrics = infer_metrics(rows, metrics)
    if not metrics:
        raise ValueError("No numeric metric columns found")
    groups = group_by_model(rows)
    rng = np.random.default_rng(seed)
    ci_rows = model_confidence_rows(groups, metrics, rng, n_boot, alpha)
    diff_rows = pairwise_rows(groups, metrics, rng, n_boot, n_perm, alpha)

    os.makedirs(output_dir, exist_ok=True)
    ci_path = os.path.join(output_dir, "model_confidence_intervals.csv")
    diff_path = os.path.join(output_dir, "pairwise_model_tests.csv")
    md_path = os.path.join(output_dir, "diagnostic_summary.md")
    json_path = os.path.join(output_dir, "metadata.json")
    overview_path = os.path.join(output_dir, "significance_overview.json")
    write_csv(ci_path, ci_rows)
    write_csv(diff_path, diff_rows)
    overview = significance_overview(diff_rows)
    metadata = {
        "input_csv": input_csv,
        "metrics": list(metrics),
        "n_boot": n_boot,
        "n_perm": n_perm,
        "seed": seed,
        "alpha": alpha,
        "models": sorted(groups),
        "significance_overview": overview,
    }
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_summary(ci_rows, diff_rows, metadata))
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    with open(overview_path, "w", encoding="utf-8") as f:
        json.dump(overview, f, indent=2)
    return {
        "model_confidence_intervals": ci_path,
        "pairwise_model_tests": diff_path,
        "diagnostic_summary": md_path,
        "metadata": json_path,
        "significance_overview": overview_path,
        "num_models": len(groups),
        "num_metrics": len(metrics),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap/permutation significance tests for robustness tables")
    parser.add_argument("--input", required=True, help="CSV with model and metric columns")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--metrics", nargs="+", default=[])
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-perm", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()
    print(json.dumps(run_significance(
        input_csv=args.input,
        output_dir=args.output_dir,
        metrics=args.metrics,
        n_boot=args.n_boot,
        n_perm=args.n_perm,
        seed=args.seed,
        alpha=args.alpha,
    ), indent=2))


if __name__ == "__main__":
    main()
