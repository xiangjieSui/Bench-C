"""
Low-cost diagnostics for Bench-C selection rationale.

The report compares candidate and selected TSV files by source/category fields
and optionally joins a score CSV to summarize corruption-inconsistency scores.
It supports release diagnostics for checking whether Bench-C is selected by
corruption-induced model instability rather than by a separate visual filter or
by simply choosing hard/text-prior questions.
"""

import argparse
import json
import os
from typing import Dict, List, Optional

import pandas as pd


DEFAULT_GROUP_COLS = ["category", "l2-category", "source", "dataset"]


def _read_table(path: str) -> pd.DataFrame:
    sep = "\t" if path.lower().endswith(".tsv") else ","
    return pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)


def _available(cols: List[str], df: pd.DataFrame) -> List[str]:
    return [c for c in cols if c in df.columns]


def category_distribution(df: pd.DataFrame, group_cols: List[str], label: str) -> pd.DataFrame:
    """Return normalized category distributions for available group columns."""
    rows = []
    for col in _available(group_cols, df):
        values = df[col].replace("", "unknown").fillna("unknown").astype(str)
        counts = values.value_counts()
        for value, count in counts.items():
            rows.append({
                "split": label,
                "column": col,
                "value": value,
                "count": int(count),
                "ratio": float(count / max(len(df), 1)),
            })
    return pd.DataFrame(rows)


def category_shift(distribution: pd.DataFrame) -> pd.DataFrame:
    """
    Compare Bench-C and candidate category ratios.

    Positive ratio_delta means the category is relatively more represented in
    Bench-C than in the candidate pool.
    """
    if distribution.empty:
        return pd.DataFrame()

    pivot = distribution.pivot_table(
        index=["column", "value"],
        columns="split",
        values=["count", "ratio"],
        fill_value=0,
        aggfunc="sum",
    )
    pivot.columns = [f"{metric}_{split}" for metric, split in pivot.columns]
    pivot = pivot.reset_index()

    for col in ["count_candidate", "count_bench_c", "ratio_candidate", "ratio_bench_c"]:
        if col not in pivot.columns:
            pivot[col] = 0

    pivot["ratio_delta"] = pivot["ratio_bench_c"] - pivot["ratio_candidate"]
    pivot["enrichment"] = pivot.apply(
        lambda row: (
            row["ratio_bench_c"] / row["ratio_candidate"]
            if row["ratio_candidate"] > 0 else float("inf")
        ),
        axis=1,
    )
    return pivot.sort_values(["column", "ratio_delta"], ascending=[True, False])


def _format_ratio(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def _format_enrichment(value: float) -> str:
    if value == float("inf"):
        return "inf"
    return f"{value:.2f}x"


def diagnostic_shift_table(shifts: pd.DataFrame, top_k: int = 8) -> str:
    """
    Render top enriched/depleted category-shift rows as Markdown tables.

    This is intentionally compact so it can be inspected with the CSV outputs.
    """
    if shifts.empty:
        return "# Bench-C Category Shift Summary\n\nNo category shifts available.\n"

    lines = ["# Bench-C Category Shift Summary", ""]
    for column in sorted(shifts["column"].dropna().unique()):
        sub = shifts[shifts["column"] == column].copy()
        enriched = sub.sort_values("ratio_delta", ascending=False).head(top_k)
        depleted = sub.sort_values("ratio_delta", ascending=True).head(top_k)

        for title, table in [
            (f"Top Enriched `{column}` Values", enriched),
            (f"Top Depleted `{column}` Values", depleted),
        ]:
            lines.extend([
                f"## {title}",
                "",
                "| Value | Bench-C | Candidate | Delta | Enrichment | Count (Bench-C/Candidate) |",
                "|---|---:|---:|---:|---:|---:|",
            ])
            for _, row in table.iterrows():
                lines.append(
                    "| {value} | {bench} | {candidate} | {delta} | {enrichment} | {counts} |".format(
                        value=row["value"],
                        bench=_format_ratio(float(row["ratio_bench_c"])),
                        candidate=_format_ratio(float(row["ratio_candidate"])),
                        delta=_format_ratio(float(row["ratio_delta"])),
                        enrichment=_format_enrichment(float(row["enrichment"])),
                        counts=f"{int(row['count_bench_c'])}/{int(row['count_candidate'])}",
                    )
                )
            lines.append("")
    return "\n".join(lines)


def score_distribution(selected: pd.DataFrame, score_csv: str, score_cols: List[str]) -> pd.DataFrame:
    """Summarize selection/inconsistency scores for selected samples."""
    scores = pd.read_csv(score_csv, dtype=str, keep_default_na=False)
    if "index" not in selected.columns or "index" not in scores.columns:
        raise ValueError("Both selected TSV and score CSV must contain an 'index' column")

    merged = selected[["index"]].merge(scores, on="index", how="left")
    rows = []
    for col in score_cols:
        if col not in merged.columns:
            continue
        vals = pd.to_numeric(merged[col], errors="coerce").dropna()
        if vals.empty:
            continue
        rows.append({
            "score": col,
            "count": int(vals.shape[0]),
            "mean": float(vals.mean()),
            "median": float(vals.median()),
            "std": float(vals.std(ddof=0)),
            "min": float(vals.min()),
            "max": float(vals.max()),
        })
    return pd.DataFrame(rows)


def example_rows(selected: pd.DataFrame, score_csv: Optional[str], score_col: str, n: int) -> pd.DataFrame:
    """Return high-scoring selected examples for qualitative inspection."""
    cols = [c for c in ["index", "question", "category", "l2-category", "answer"] if c in selected.columns]
    examples = selected[cols].copy()
    if score_csv and score_col:
        scores = pd.read_csv(score_csv, dtype=str, keep_default_na=False)
        if "index" in scores.columns and score_col in scores.columns:
            examples = examples.merge(scores[["index", score_col]], on="index", how="left")
            examples[score_col] = pd.to_numeric(examples[score_col], errors="coerce")
            return examples.sort_values(score_col, ascending=False).head(n)
    return examples.head(n)


def run_diagnostics(
    candidate_tsv: str,
    selected_tsv: str,
    output_dir: str,
    score_csv: Optional[str] = None,
    score_cols: Optional[List[str]] = None,
    group_cols: Optional[List[str]] = None,
    example_score_col: str = "average_gini_score",
    num_examples: int = 20,
) -> Dict[str, int]:
    """Run selection diagnostics and write CSV/JSON reports."""
    os.makedirs(output_dir, exist_ok=True)
    group_cols = group_cols or DEFAULT_GROUP_COLS
    score_cols = score_cols or ["average_gini_score", "end_score", "sampled_val"]

    candidate = _read_table(candidate_tsv)
    selected = _read_table(selected_tsv)

    dist = pd.concat([
        category_distribution(candidate, group_cols, "candidate"),
        category_distribution(selected, group_cols, "bench_c"),
    ], ignore_index=True)
    dist.to_csv(os.path.join(output_dir, "category_distribution.csv"), index=False)

    shifts = category_shift(dist)
    shifts.to_csv(os.path.join(output_dir, "category_shift.csv"), index=False)
    with open(os.path.join(output_dir, "diagnostic_category_shift.md"), "w", encoding="utf-8") as f:
        f.write(diagnostic_shift_table(shifts))

    if score_csv:
        score_stats = score_distribution(selected, score_csv, score_cols)
        score_stats.to_csv(os.path.join(output_dir, "selected_score_distribution.csv"), index=False)

    examples = example_rows(selected, score_csv, example_score_col, num_examples)
    examples.to_csv(os.path.join(output_dir, "selected_examples.csv"), index=False)

    metadata = {
        "candidate_rows": int(len(candidate)),
        "selected_rows": int(len(selected)),
        "group_cols": _available(group_cols, candidate) or _available(group_cols, selected),
        "score_csv": score_csv,
    }
    with open(os.path.join(output_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Bench-C selection diagnostics")
    parser.add_argument("--candidate", required=True, help="Candidate TSV/CSV")
    parser.add_argument("--selected", required=True, help="Selected Bench-C TSV/CSV")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--score-csv", default=None, help="Optional selection score CSV")
    parser.add_argument("--score-cols", nargs="+", default=None, help="Score columns to summarize")
    parser.add_argument("--group-cols", nargs="+", default=None, help="Category/source columns to compare")
    parser.add_argument("--example-score-col", default="average_gini_score", help="Score used to rank examples")
    parser.add_argument("--num-examples", type=int, default=20, help="Number of examples to save")
    args = parser.parse_args()

    result = run_diagnostics(
        candidate_tsv=args.candidate,
        selected_tsv=args.selected,
        output_dir=args.output_dir,
        score_csv=args.score_csv,
        score_cols=args.score_cols,
        group_cols=args.group_cols,
        example_score_col=args.example_score_col,
        num_examples=args.num_examples,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
