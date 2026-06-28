"""
Create diagnostic metric-comparison reports from Bench-C summaries.

Inputs are one or more ``summary_by_distortion.csv`` files produced by
``src.summary``. The script aggregates response-level and structure-level
diagnostic metrics. The Markdown report keeps the core public metrics compact;
the CSV outputs preserve all available columns for downstream analysis.
"""

import argparse
import json
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


METRIC_COLUMNS = [
    "dAccuracy",
    "mean_RAS",
    "mean_top1_consistency",
    "mean_dConfidence",
    "mean_dBrier",
    "mean_dNLL",
    "mean_JS",
    "dECE",
    "absolute_robustness",
    "relative_robustness",
]

def _infer_model(path: str, explicit: Optional[str], idx: int) -> str:
    if explicit:
        return explicit
    parent = os.path.basename(os.path.dirname(os.path.abspath(path)))
    return parent or f"model_{idx}"


def _safe_corr(left: pd.Series, right: pd.Series, method: str) -> float:
    valid = left.notna() & right.notna()
    if valid.sum() < 2:
        return np.nan
    lvals = left[valid]
    rvals = right[valid]
    if lvals.nunique() < 2 or rvals.nunique() < 2:
        return np.nan
    return float(lvals.corr(rvals, method=method))


def load_summaries(paths: List[str], model_names: Optional[List[str]] = None) -> pd.DataFrame:
    """Load and concatenate summary CSVs with model labels."""
    frames = []
    model_names = model_names or []
    for idx, path in enumerate(paths):
        df = pd.read_csv(path)
        if "distortion" not in df.columns or "severity" not in df.columns:
            raise ValueError(f"{path} must contain distortion and severity columns")
        model = _infer_model(path, model_names[idx] if idx < len(model_names) else None, idx)
        df = df.copy()
        df["model"] = model
        frames.append(df)
    if not frames:
        raise ValueError("At least one summary CSV is required")
    return pd.concat(frames, ignore_index=True)


def aggregate_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate metric columns by model."""
    existing = [c for c in METRIC_COLUMNS if c in df.columns]
    grouped = df.groupby("model", as_index=False)[existing].mean()
    if "mean_RAS" in grouped.columns:
        grouped = grouped.sort_values("mean_RAS", ascending=False)
    return grouped


def severity_monotonicity(df: pd.DataFrame) -> pd.DataFrame:
    """Estimate severity monotonicity per model, distortion, and metric."""
    rows = []
    metrics = [c for c in METRIC_COLUMNS if c in df.columns]
    for (model, distortion), group in df.groupby(["model", "distortion"]):
        if group["severity"].nunique() < 2:
            continue
        sev = pd.to_numeric(group["severity"], errors="coerce")
        for metric in metrics:
            vals = pd.to_numeric(group[metric], errors="coerce")
            corr = _safe_corr(sev, vals, method="spearman")
            rows.append({
                "model": model,
                "distortion": distortion,
                "metric": metric,
                "spearman_severity": float(corr) if not pd.isna(corr) else np.nan,
            })
    return pd.DataFrame(rows)


def render_diagnostic_summary(
    aggregate: pd.DataFrame,
    monotonicity: pd.DataFrame,
) -> str:
    """Render a compact Markdown summary for the metric comparison section."""
    lines = [
        "# Metric Comparison Summary",
        "",
        "## Model-Level Metric Averages",
        "",
        "| Model | dAcc | RAS | Top-1 Consistency | dConfidence | dECE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in aggregate.iterrows():
        def val(col: str) -> str:
            return f"{float(row[col]):.3f}" if col in row and not pd.isna(row[col]) else "nan"
        lines.append(
            f"| {row['model']} | {val('dAccuracy')} | {val('mean_RAS')} | "
            f"{val('mean_top1_consistency')} | {val('mean_dConfidence')} | "
            f"{val('dECE')} |"
        )

    lines.extend([
        "",
        "## Severity Monotonicity Snapshot",
        "",
        "| Metric | Mean Spearman(severity, metric) |",
        "|---|---:|",
    ])
    if monotonicity.empty:
        lines.append("| - | - |")
    else:
        by_metric = monotonicity.groupby("metric", as_index=False)["spearman_severity"].mean()
        for _, row in by_metric.iterrows():
            lines.append(f"| {row['metric']} | {float(row['spearman_severity']):.3f} |")

    lines.extend([
        "",
        "## Diagnostic Interpretation",
        "",
        "Use this report to inspect response-level and structure-level robustness trends. "
        "RAS summarizes paired clean-to-corrupted distribution changes; accuracy and "
        "top-1 consistency provide the response-level reference.",
    ])
    return "\n".join(lines)


def run_metric_comparison(
    summaries: List[str],
    output_dir: str,
    model_names: Optional[List[str]] = None,
) -> Dict[str, str]:
    """Run metric comparison and write CSV/Markdown reports."""
    os.makedirs(output_dir, exist_ok=True)
    df = load_summaries(summaries, model_names)
    df.to_csv(os.path.join(output_dir, "combined_summary.csv"), index=False)

    aggregate = aggregate_metrics(df)
    monotonicity = severity_monotonicity(df)

    aggregate.to_csv(os.path.join(output_dir, "metric_model_summary.csv"), index=False)
    monotonicity.to_csv(os.path.join(output_dir, "severity_monotonicity.csv"), index=False)

    with open(os.path.join(output_dir, "diagnostic_summary.md"), "w", encoding="utf-8") as f:
        f.write(render_diagnostic_summary(aggregate, monotonicity))

    metadata = {"summaries": summaries, "model_names": model_names or [], "rows": int(len(df))}
    with open(os.path.join(output_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return {
        "metric_model_summary": os.path.join(output_dir, "metric_model_summary.csv"),
        "severity_monotonicity": os.path.join(output_dir, "severity_monotonicity.csv"),
        "diagnostic_summary": os.path.join(output_dir, "diagnostic_summary.md"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create Bench-C metric comparison reports")
    parser.add_argument("--summaries", nargs="+", required=True, help="summary_by_distortion.csv files")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--model-names", nargs="+", default=None, help="Optional model labels matching --summaries")
    args = parser.parse_args()

    print(json.dumps(run_metric_comparison(args.summaries, args.output_dir, args.model_names), indent=2))


if __name__ == "__main__":
    main()
