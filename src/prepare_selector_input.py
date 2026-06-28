"""
Prepare selector-sensitivity input scaffolds from the fixed Bench-C split.

This helper does not create new benchmark questions or a new selected subset.
It joins the existing candidate TSV and Bench-C TSV, marks which candidate rows
are in the official split, and optionally merges real selector-score CSV files.
Without score columns, the output is a scaffold only and should not be used as
evidence for selector sensitivity.
"""

import argparse
import json
import os
from typing import Dict, List, Optional

import pandas as pd


METADATA_COLUMNS = {
    "index", "image", "image_path", "question", "hint", "answer",
    "category", "l2-category", "end_score", "average_gini_score",
    "sampled_val", "index_norm", "image_name", "is_selected",
}


def _read_table(path: str) -> pd.DataFrame:
    sep = "\t" if path.lower().endswith(".tsv") else ","
    return pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)


def _score_columns(df: pd.DataFrame) -> List[str]:
    cols: List[str] = []
    for col in df.columns:
        if col in METADATA_COLUMNS:
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.notna().sum() > 0:
            cols.append(col)
    return cols


def _merge_score_csvs(base: pd.DataFrame, score_csvs: List[str]) -> pd.DataFrame:
    """Merge released selector-score artifacts into the candidate scaffold.

    Score files are joined by `index`. They provide the Gini/semantic/model
    columns that explain why rows were selected; without them the scaffold only
    records official split membership.
    """
    merged = base.copy()
    for path in score_csvs:
        scores = pd.read_csv(path, dtype=str, keep_default_na=False)
        if "index" not in scores.columns:
            raise ValueError(f"{path} must contain an index column")
        overlap = [col for col in scores.columns if col != "index" and col in merged.columns]
        if overlap:
            scores = scores.rename(columns={col: f"{os.path.splitext(os.path.basename(path))[0]}_{col}" for col in overlap})
        merged = merged.merge(scores, on="index", how="left")
    return merged


def prepare_selector_input(
    candidate_tsv: str,
    selected_tsv: str,
    output_csv: str,
    score_csvs: Optional[List[str]] = None,
    report_json: Optional[str] = None,
) -> Dict[str, object]:
    """Create a selector-sensitivity input scaffold or scored input CSV."""
    candidate = _read_table(candidate_tsv)
    selected = _read_table(selected_tsv)
    if "index" not in candidate.columns or "index" not in selected.columns:
        raise ValueError("candidate and selected TSVs must both contain an index column")

    selected_ids = set(selected["index"].astype(str))
    cols = [col for col in ["index", "category", "l2-category", "question", "answer", "image_path"] if col in candidate.columns]
    out = candidate[cols].copy()
    out["is_selected"] = out["index"].astype(str).isin(selected_ids).astype(int)
    out = _merge_score_csvs(out, score_csvs or [])

    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    out.to_csv(output_csv, index=False)

    selector_cols = _score_columns(out)
    has_gini = "average_gini_score" in out.columns
    has_semantic = "sampled_val" in out.columns
    status = "ready" if has_gini or selector_cols else "scaffold_only"
    missing = []
    if not has_gini and not selector_cols:
        missing.append("average_gini_score or numeric selector columns")
    if not has_semantic:
        missing.append("sampled_val for semantic-only and alpha-sweep variants")

    report = {
        "status": status,
        "output_csv": output_csv,
        "candidate_rows": int(len(candidate)),
        "selected_rows": int(len(selected)),
        "marked_selected_rows": int(out["is_selected"].sum()),
        "score_csvs": score_csvs or [],
        "has_average_gini_score": has_gini,
        "has_sampled_val": has_semantic,
        "selector_columns": selector_cols,
        "missing_for_full_sensitivity": missing,
        "note": (
            "Use this scaffold to join real selector scores. Do not treat a "
            "scaffold_only output as selector-sensitivity evidence."
        ),
    }
    if report_json:
        os.makedirs(os.path.dirname(report_json) or ".", exist_ok=True)
        with open(report_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare selector-sensitivity input scaffold")
    parser.add_argument("--candidate-tsv", default="data/candidate_sets/candidate_sets.tsv")
    parser.add_argument("--selected-tsv", default="data/bench_c/bench_c.tsv")
    parser.add_argument("--output-csv", default="results/selection/end_scores_skeleton.csv")
    parser.add_argument(
        "--score-csvs",
        nargs="+",
        default=None,
        help=(
            "Optional selector/Gini/semantic score CSVs to merge by index. "
            "Without this, the output only marks official split membership."
        ),
    )
    parser.add_argument("--report-json", default="results/selection/end_scores_skeleton_report.json")
    args = parser.parse_args()
    print(json.dumps(prepare_selector_input(
        candidate_tsv=args.candidate_tsv,
        selected_tsv=args.selected_tsv,
        output_csv=args.output_csv,
        score_csvs=args.score_csvs,
        report_json=args.report_json,
    ), indent=2))


if __name__ == "__main__":
    main()
