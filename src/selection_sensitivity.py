"""
Selector sensitivity analysis for Bench-C construction.

The script consumes a CSV with one row per candidate sample. Required columns:
    index

Useful optional columns:
    average_gini_score, sampled_val, category, l2-category
    one or more selector/model score columns

It produces selection variants for gini-only, semantic-only, combined,
leave-one-selector-out, alpha sweeps, and seed perturbations, then summarizes
overlap and category composition.
"""

import argparse
import json
import os
from itertools import combinations
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd


def _numeric(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce").fillna(0.0)


def _minmax(series: pd.Series) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce").fillna(0.0)
    lo = float(series.min())
    hi = float(series.max())
    if hi - lo <= 1e-12:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - lo) / (hi - lo)


def infer_selector_columns(df: pd.DataFrame) -> List[str]:
    """Infer selector/model score columns while excluding metadata columns."""
    excluded = {
        "index", "image", "image_path", "question", "hint", "answer",
        "category", "l2-category", "end_score", "average_gini_score",
        "sampled_val", "index_norm", "image_name",
    }
    candidates = []
    for col in df.columns:
        if col in excluded:
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.notna().sum() > 0:
            candidates.append(col)
    return candidates


def compute_score(
    df: pd.DataFrame,
    selector_cols: Optional[List[str]],
    alpha_gini: float,
    alpha_semantic: float,
) -> pd.Series:
    """Compute a normalized combined score for one selection variant."""
    parts = []
    if selector_cols:
        selector_score = df[selector_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).mean(axis=1)
        parts.append(alpha_gini * _minmax(selector_score))
    elif "average_gini_score" in df.columns:
        parts.append(alpha_gini * _minmax(_numeric(df, "average_gini_score")))

    if "sampled_val" in df.columns:
        parts.append(alpha_semantic * _minmax(_numeric(df, "sampled_val")))

    if not parts:
        raise ValueError("No usable score columns found. Provide selector columns or average_gini_score/sampled_val.")
    score = parts[0].copy()
    for part in parts[1:]:
        score = score + part
    return score


def compute_gini_score(df: pd.DataFrame, selector_cols: Optional[List[str]]) -> pd.Series:
    """Compute the discriminative/Gini component for selection."""
    if selector_cols:
        selector_score = df[selector_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).mean(axis=1)
        return _minmax(selector_score)
    if "average_gini_score" in df.columns:
        return _minmax(_numeric(df, "average_gini_score"))
    raise ValueError("No Gini/selector score columns found")


def compute_semantic_score(df: pd.DataFrame) -> pd.Series:
    """Compute the semantic-diversity component for selection."""
    if "sampled_val" not in df.columns:
        raise ValueError("No sampled_val column found for semantic-only selection")
    return _minmax(_numeric(df, "sampled_val"))


def select_top(df: pd.DataFrame, score: pd.Series, sample_size: int) -> pd.DataFrame:
    """Select top-scoring samples."""
    tmp = df.copy()
    tmp["_selection_score"] = score
    return tmp.sort_values(["_selection_score", "index"], ascending=[False, True]).head(sample_size)


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    aa = set(map(str, a))
    bb = set(map(str, b))
    if not aa and not bb:
        return 1.0
    return len(aa & bb) / float(len(aa | bb))


def summarize_variants(variants: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Create pairwise overlap table for selected subsets."""
    rows = []
    for left, right in combinations(sorted(variants), 2):
        rows.append({
            "left": left,
            "right": right,
            "jaccard": jaccard(variants[left]["index"], variants[right]["index"]),
            "left_size": len(variants[left]),
            "right_size": len(variants[right]),
        })
    return pd.DataFrame(rows)


def summarize_categories(variants: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Summarize category/l2-category composition for each selection variant."""
    rows = []
    for name, subset in variants.items():
        for col in ["category", "l2-category"]:
            if col not in subset.columns:
                continue
            counts = subset[col].fillna("unknown").astype(str).value_counts(normalize=True)
            for value, ratio in counts.items():
                rows.append({
                    "variant": name,
                    "column": col,
                    "value": value,
                    "ratio": float(ratio),
                    "count": int((subset[col].fillna("unknown").astype(str) == value).sum()),
                })
    return pd.DataFrame(rows)


def render_diagnostic_summary(overlap: pd.DataFrame, categories: pd.DataFrame, metadata: Dict) -> str:
    """Render a compact Markdown summary for selector sensitivity."""
    lines = [
        "# Selector Sensitivity Summary",
        "",
        "## Setup",
        "",
        f"- Sample size per variant: {metadata.get('sample_size')}",
        f"- Number of selection variants: {metadata.get('num_variants')}",
        f"- Selector columns: {', '.join(metadata.get('selector_cols') or []) or 'average_gini_score fallback'}",
        f"- Seed perturbation noise std: {metadata.get('noise_std')}",
        "",
        "## Pairwise Overlap",
        "",
    ]
    if overlap.empty:
        lines.append("No pairwise overlap rows were generated.")
    else:
        top = overlap.sort_values("jaccard", ascending=False).head(12)
        low = overlap.sort_values("jaccard", ascending=True).head(12)
        for title, table in [("Highest-Overlap Variant Pairs", top), ("Lowest-Overlap Variant Pairs", low)]:
            lines.extend([
                f"### {title}",
                "",
                "| Left | Right | Jaccard | Sizes |",
                "|---|---|---:|---:|",
            ])
            for _, row in table.iterrows():
                lines.append(
                    f"| {row['left']} | {row['right']} | {float(row['jaccard']):.3f} | "
                    f"{int(row['left_size'])}/{int(row['right_size'])} |"
                )
            lines.append("")

    lines.extend([
        "## Category Composition Snapshot",
        "",
    ])
    if categories.empty:
        lines.append("No category composition rows were generated.")
    else:
        for col in ["category", "l2-category"]:
            sub = categories[categories["column"] == col]
            if sub.empty:
                continue
            lines.extend([
                f"### Top `{col}` Values by Variant",
                "",
                "| Variant | Value | Ratio | Count |",
                "|---|---|---:|---:|",
            ])
            for variant, group in sub.groupby("variant"):
                group = group.sort_values("ratio", ascending=False).head(3)
                for _, row in group.iterrows():
                    lines.append(
                        f"| {variant} | {row['value']} | {100.0 * float(row['ratio']):.2f}% | "
                        f"{int(row['count'])} |"
                    )
            lines.append("")

    lines.extend([
        "## Diagnostic Interpretation",
        "",
        "Use this table to argue that Bench-C conclusions are not tied to a single selector configuration. "
        "If exact sample overlap is moderate, emphasize whether category coverage and downstream model rankings remain stable.",
    ])
    return "\n".join(lines)


def run_sensitivity(
    input_csv: str,
    output_dir: str,
    sample_size: int,
    selector_cols: Optional[List[str]] = None,
    alpha_values: Optional[List[float]] = None,
    seeds: Optional[List[int]] = None,
    noise_std: float = 0.01,
) -> Dict[str, int]:
    """Run selector sensitivity analysis and write reports."""
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(input_csv, dtype=str, keep_default_na=False)
    if "index" not in df.columns:
        raise ValueError("input CSV must contain an 'index' column")

    selector_cols = selector_cols or infer_selector_columns(df)
    alpha_values = alpha_values or [0.0, 0.25, 0.5, 0.75, 1.0]
    seeds = seeds or [0, 1, 2, 3, 4]
    sample_size = min(sample_size, len(df))

    variants: Dict[str, pd.DataFrame] = {}

    if selector_cols or "average_gini_score" in df.columns:
        variants["gini_only"] = select_top(df, compute_gini_score(df, selector_cols), sample_size)
    if "sampled_val" in df.columns:
        variants["semantic_only"] = select_top(df, compute_semantic_score(df), sample_size)

    variants["combined"] = select_top(df, compute_score(df, selector_cols, 1.0, 1.0), sample_size)

    for col in selector_cols:
        keep = [c for c in selector_cols if c != col]
        if keep:
            variants[f"leave_out_{col}"] = select_top(df, compute_score(df, keep, 1.0, 1.0), sample_size)

    for alpha in alpha_values:
        variants[f"alpha_gini_{alpha:.2f}"] = select_top(
            df,
            compute_score(df, selector_cols, alpha, 1.0 - alpha),
            sample_size,
        )

    base_score = compute_score(df, selector_cols, 1.0, 1.0)
    for seed in seeds:
        rng = np.random.default_rng(seed)
        noisy = base_score + rng.normal(0.0, noise_std, size=len(base_score))
        variants[f"seed_{seed}"] = select_top(df, noisy, sample_size)

    selected_dir = os.path.join(output_dir, "selected_variants")
    os.makedirs(selected_dir, exist_ok=True)
    for name, subset in variants.items():
        subset.drop(columns=[c for c in ["_selection_score"] if c in subset.columns]).to_csv(
            os.path.join(selected_dir, f"{name}.csv"),
            index=False,
        )

    overlap = summarize_variants(variants)
    categories = summarize_categories(variants)
    overlap.to_csv(os.path.join(output_dir, "variant_overlap.csv"), index=False)
    categories.to_csv(os.path.join(output_dir, "category_composition.csv"), index=False)

    metadata = {
        "input_csv": input_csv,
        "sample_size": sample_size,
        "selector_cols": selector_cols,
        "num_variants": len(variants),
        "noise_std": noise_std,
    }
    with open(os.path.join(output_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    with open(os.path.join(output_dir, "diagnostic_summary.md"), "w", encoding="utf-8") as f:
        f.write(render_diagnostic_summary(overlap, categories, metadata))
    return {"num_variants": len(variants), "sample_size": sample_size}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Bench-C selector sensitivity analysis")
    parser.add_argument("--input", required=True, help="Selection score CSV")
    parser.add_argument("--output-dir", required=True, help="Output report directory")
    parser.add_argument("--sample-size", type=int, default=849, help="Number of samples per variant")
    parser.add_argument("--selector-cols", nargs="+", default=None, help="Explicit selector/model score columns")
    parser.add_argument("--alpha-values", nargs="+", type=float, default=None, help="Gini weight sweep values")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Seeds for noisy score perturbation")
    parser.add_argument("--noise-std", type=float, default=0.01, help="Gaussian noise std for seed sensitivity")
    args = parser.parse_args()

    result = run_sensitivity(
        input_csv=args.input,
        output_dir=args.output_dir,
        sample_size=args.sample_size,
        selector_cols=args.selector_cols,
        alpha_values=args.alpha_values,
        seeds=args.seeds,
        noise_std=args.noise_std,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
