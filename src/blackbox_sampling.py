"""
Summarize black-box option-distribution estimates for Bench-C.

The script reads outputs produced by ``src.evaluate --distribution_mode sampling``.
It can also compare the sampling-estimated option distributions with an optional
reference/direct-logit evaluation file on the same subset.
"""

import argparse
import json
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

try:
    from .metrics import entropy, js_divergence, normalize_probs
except ImportError:  # pragma: no cover - supports direct script imports in tests
    from metrics import entropy, js_divergence, normalize_probs


OPTION_LABELS = ["A", "B", "C", "D", "E"]


def _load_eval(path: str) -> pd.DataFrame:
    """Load evaluation JSON/CSV into a per-sample DataFrame."""
    if path.lower().endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        rows = payload.get("per_sample", payload if isinstance(payload, list) else [])
        return pd.DataFrame(rows)
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _parse_distribution(value: object) -> Dict[str, float]:
    if isinstance(value, dict):
        payload = value
    else:
        text = str(value).strip()
        if not text:
            return {}
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return {}

    out = {}
    for key, val in payload.items():
        label = str(key).strip().upper()[:1]
        if label in OPTION_LABELS:
            try:
                out[label] = float(val)
            except (TypeError, ValueError):
                continue
    return out


def _dist_vector(dist: Dict[str, float], labels: List[str]) -> np.ndarray:
    return normalize_probs([dist.get(label, 0.0) for label in labels])


def _pred_from_dist(dist: Dict[str, float]) -> str:
    if not dist:
        return ""
    return max(dist, key=dist.get)


def _norm_label(value: object) -> str:
    text = str(value).strip().upper()
    return text[:1] if text else ""


def prepare(path: str, prefix: str) -> pd.DataFrame:
    """Normalize one evaluation file for summary/comparison."""
    df = _load_eval(path)
    if "index" not in df.columns:
        raise ValueError(f"{path} must contain an index column")

    out = pd.DataFrame()
    out["index"] = df["index"].astype(str)

    dist_col = "option_distribution" if "option_distribution" in df.columns else None
    distributions = [_parse_distribution(v) for v in df[dist_col]] if dist_col else [{} for _ in range(len(df))]
    out[f"distribution_{prefix}"] = distributions
    out[f"pred_{prefix}"] = [
        _norm_label(row.get("pred_label", "")) or _pred_from_dist(dist)
        for row, dist in zip(df.to_dict("records"), distributions)
    ]

    if "gt_label" in df.columns:
        out[f"gt_{prefix}"] = df["gt_label"].apply(_norm_label)
    elif "answer" in df.columns:
        out[f"gt_{prefix}"] = df["answer"].apply(_norm_label)
    else:
        out[f"gt_{prefix}"] = ""

    if "confidence" in df.columns:
        out[f"confidence_{prefix}"] = pd.to_numeric(df["confidence"], errors="coerce")
    else:
        out[f"confidence_{prefix}"] = [float(max(dist.values())) if dist else np.nan for dist in distributions]

    if "sample_count" in df.columns:
        out[f"sample_count_{prefix}"] = pd.to_numeric(df["sample_count"], errors="coerce")
    else:
        out[f"sample_count_{prefix}"] = np.nan

    if "sampling_temperature" in df.columns:
        out[f"sampling_temperature_{prefix}"] = pd.to_numeric(df["sampling_temperature"], errors="coerce")
    else:
        out[f"sampling_temperature_{prefix}"] = np.nan

    out[f"has_distribution_{prefix}"] = [bool(dist) for dist in distributions]
    out[f"entropy_{prefix}"] = [
        entropy(_dist_vector(dist, OPTION_LABELS), len(OPTION_LABELS)) if dist else np.nan
        for dist in distributions
    ]
    out[f"correct_{prefix}"] = [
        bool(gt and pred == gt)
        for pred, gt in zip(out[f"pred_{prefix}"], out[f"gt_{prefix}"])
    ]
    return out


def summarize_sampling(df: pd.DataFrame, prefix: str = "sampling") -> pd.DataFrame:
    """Aggregate black-box sampling quality/control metadata."""
    mean_sample_count = float(df[f"sample_count_{prefix}"].mean())
    sampling_temperature = (
        float(df[f"sampling_temperature_{prefix}"].dropna().iloc[0])
        if df[f"sampling_temperature_{prefix}"].dropna().shape[0] else np.nan
    )
    rows = [{
        "rows": int(len(df)),
        "rows_with_distribution": int(df[f"has_distribution_{prefix}"].sum()),
        "accuracy": float(df[f"correct_{prefix}"].mean()) if len(df) else np.nan,
        "mean_confidence": float(df[f"confidence_{prefix}"].mean()),
        "mean_entropy": float(df[f"entropy_{prefix}"].mean()),
        "mean_sample_count": mean_sample_count,
        "sample_count": mean_sample_count,
        "sampling_temperature": sampling_temperature,
        "unique_sampling_temperatures": int(df[f"sampling_temperature_{prefix}"].dropna().nunique()),
    }]
    return pd.DataFrame(rows)


def compare_reference(sampling: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Compare sampling-estimated distributions with a reference evaluation."""
    merged = sampling.merge(reference, on="index", how="inner", suffixes=("", ""))
    js_values = []
    top1_agree = []
    for _, row in merged.iterrows():
        left = row["distribution_sampling"]
        right = row["distribution_reference"]
        if left and right:
            js_values.append(js_divergence(_dist_vector(left, OPTION_LABELS), _dist_vector(right, OPTION_LABELS)))
        else:
            js_values.append(np.nan)
        top1_agree.append(float(row["pred_sampling"] == row["pred_reference"]))

    merged["js_sampling_vs_reference"] = js_values
    merged["top1_agreement"] = top1_agree
    return merged


def render_diagnostic_summary(
    sampling_summary: pd.DataFrame,
    comparison: Optional[pd.DataFrame],
    sampling_path: str,
    reference_path: Optional[str],
) -> str:
    """Render a black-box sampling diagnostic summary."""
    row = sampling_summary.iloc[0]
    lines = [
        "# Black-Box Sampling Summary",
        "",
        "## Sampling Run",
        "",
        f"- Sampling file: `{sampling_path}`",
        f"- Rows: {int(row['rows'])}",
        f"- Rows with option distributions: {int(row['rows_with_distribution'])}",
        f"- Mean sample count: {row['mean_sample_count']:.2f}",
        f"- Sampling temperature: {row['sampling_temperature']:.3f}" if not pd.isna(row["sampling_temperature"]) else "- Sampling temperature: unavailable",
        f"- Accuracy: {row['accuracy']:.3f}",
        f"- Mean confidence: {row['mean_confidence']:.3f}",
        f"- Mean normalized entropy: {row['mean_entropy']:.3f}",
        "",
    ]

    if comparison is not None:
        conf_corr = comparison["confidence_sampling"].corr(comparison["confidence_reference"], method="spearman")
        lines.extend([
            "## Sampling vs Reference",
            "",
            f"- Reference file: `{reference_path}`",
            f"- Shared rows: {len(comparison)}",
            f"- Top-1 agreement: {comparison['top1_agreement'].mean():.3f}",
            f"- Mean JS divergence: {comparison['js_sampling_vs_reference'].mean():.3f}",
            f"- Spearman confidence correlation: {conf_corr:.3f}" if not pd.isna(conf_corr) else "- Spearman confidence correlation: nan",
            "",
            "| Index | Sampling Pred | Reference Pred | Top-1 Agree | JS |",
            "|---|---|---|---:|---:|",
        ])
        preview = comparison.sort_values("js_sampling_vs_reference", ascending=False, na_position="last").head(20)
        for _, item in preview.iterrows():
            lines.append(
                f"| {item['index']} | {item['pred_sampling']} | {item['pred_reference']} | "
                f"{item['top1_agreement']:.0f} | {item['js_sampling_vs_reference']:.3f} |"
            )
        lines.append("")
    else:
        lines.extend([
            "## Sampling vs Reference",
            "",
            "No direct-logit/reference file was provided. Treat this as a black-box applicability summary, not as evidence of exact agreement with direct logits.",
            "",
        ])

    lines.extend([
        "## Diagnostic Interpretation",
        "",
        "Use this result to assess black-box applicability. Repeated stochastic decoding estimates option distributions without privileged logits, "
        "but reports should include sample count, temperature, and the extra inference cost. If a reference/direct-logit file is provided, "
        "use top-1 agreement, JS divergence, and confidence correlation as consistency evidence rather than claiming exact equivalence.",
    ])
    return "\n".join(lines)


def run_blackbox_summary(
    sampling_path: str,
    output_dir: str,
    reference_path: Optional[str] = None,
) -> Dict[str, str]:
    """Run black-box sampling summary and optional reference comparison."""
    os.makedirs(output_dir, exist_ok=True)
    sampling = prepare(sampling_path, "sampling")
    sampling_summary = summarize_sampling(sampling, "sampling")
    sampling_summary.to_csv(os.path.join(output_dir, "sampling_summary.csv"), index=False)

    comparison = None
    comparison_path = None
    if reference_path:
        reference = prepare(reference_path, "reference")
        comparison = compare_reference(sampling, reference)
        comparison_path = os.path.join(output_dir, "sampling_reference_comparison.csv")
        comparison.drop(columns=["distribution_sampling", "distribution_reference"]).to_csv(comparison_path, index=False)

    with open(os.path.join(output_dir, "diagnostic_summary.md"), "w", encoding="utf-8") as f:
        f.write(render_diagnostic_summary(sampling_summary, comparison, sampling_path, reference_path))

    result = {
        "sampling_summary": os.path.join(output_dir, "sampling_summary.csv"),
        "diagnostic_summary": os.path.join(output_dir, "diagnostic_summary.md"),
    }
    if comparison_path:
        result["sampling_reference_comparison"] = comparison_path
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize black-box sampling outputs")
    parser.add_argument("--sampling", required=True, help="Sampling evaluation JSON/CSV")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--reference", default=None, help="Optional direct-logit/reference evaluation JSON/CSV")
    args = parser.parse_args()

    print(json.dumps(run_blackbox_summary(args.sampling, args.output_dir, args.reference), indent=2))


if __name__ == "__main__":
    main()
