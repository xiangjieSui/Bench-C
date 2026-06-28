"""Reconstruct and validate the released Bench-C split.

This CLI is intentionally conservative: exact reconstruction of the public
split uses the released candidate pool plus the official TSV when available.
The selector-score CSV is merged into the report as provenance for the sampling
process, but the current released score file is not treated as the sole source
of truth because it may be an analysis scaffold rather than a complete split
manifest.
"""

import argparse
import json
import os
from typing import Dict, List, Optional, Set

import pandas as pd


TRUTHY_SELECTED = {"1", "1.0", "true", "True", "TRUE", "yes", "Yes", "YES"}


def _read_table(path: str) -> pd.DataFrame:
    sep = "\t" if path.lower().endswith(".tsv") else ","
    return pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)


def _write_json(path: str, payload: Dict[str, object]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _ids_from_official(official_tsv: str) -> List[str]:
    official = _read_table(official_tsv)
    if "index" not in official.columns:
        raise ValueError(f"{official_tsv} must contain an index column")
    return official["index"].astype(str).tolist()


def _ids_from_scores(selector_scores: str) -> List[str]:
    scores = _read_table(selector_scores)
    if "index" not in scores.columns:
        raise ValueError(f"{selector_scores} must contain an index column")
    if "is_selected" not in scores.columns:
        raise ValueError(
            f"{selector_scores} must contain is_selected when --official-tsv is omitted"
        )
    mask = scores["is_selected"].astype(str).isin(TRUTHY_SELECTED)
    return scores.loc[mask, "index"].astype(str).tolist()


def _score_summary(selector_scores: Optional[str], selected_ids: Set[str]) -> Dict[str, object]:
    if not selector_scores:
        return {"provided": False}

    scores = _read_table(selector_scores)
    if "index" not in scores.columns:
        raise ValueError(f"{selector_scores} must contain an index column")

    score_ids = set(scores["index"].astype(str))
    summary: Dict[str, object] = {
        "provided": True,
        "path": selector_scores,
        "rows": int(len(scores)),
        "rows_matching_reconstructed_split": int(len(score_ids & selected_ids)),
        "missing_reconstructed_ids": sorted(selected_ids - score_ids)[:20],
    }

    if "is_selected" in scores.columns:
        score_selected = set(
            scores.loc[scores["is_selected"].astype(str).isin(TRUTHY_SELECTED), "index"].astype(str)
        )
        summary.update({
            "is_selected_rows": int(len(score_selected)),
            "is_selected_matches_reconstructed": bool(score_selected == selected_ids),
            "is_selected_missing_ids": sorted(selected_ids - score_selected)[:20],
            "is_selected_extra_ids": sorted(score_selected - selected_ids)[:20],
        })

    for column in ["average_gini_score", "sampled_val"]:
        summary[f"has_{column}"] = column in scores.columns
    return summary


def reconstruct_bench_c(
    candidate_tsv: str,
    output_tsv: str,
    selector_scores: Optional[str] = None,
    official_tsv: Optional[str] = None,
    report_json: Optional[str] = None,
) -> Dict[str, object]:
    """Write a reconstructed Bench-C TSV and return a validation report."""
    candidate = _read_table(candidate_tsv)
    if "index" not in candidate.columns:
        raise ValueError(f"{candidate_tsv} must contain an index column")

    if official_tsv:
        selected_ids_ordered = _ids_from_official(official_tsv)
        selection_source = "official_tsv"
    elif selector_scores:
        selected_ids_ordered = _ids_from_scores(selector_scores)
        selection_source = "selector_scores_is_selected"
    else:
        raise ValueError("Provide --official-tsv or --selector-scores")

    selected_ids = set(selected_ids_ordered)
    candidate_ids = set(candidate["index"].astype(str))
    missing_from_candidate = sorted(selected_ids - candidate_ids)
    if missing_from_candidate:
        raise ValueError(
            "Selected ids are missing from candidate TSV: "
            + ", ".join(missing_from_candidate[:20])
        )

    candidate_indexed = candidate.set_index(candidate["index"].astype(str), drop=False)
    reconstructed = candidate_indexed.loc[selected_ids_ordered].reset_index(drop=True)

    os.makedirs(os.path.dirname(output_tsv) or ".", exist_ok=True)
    reconstructed.to_csv(output_tsv, sep="\t", index=False)

    report: Dict[str, object] = {
        "status": "reconstructed",
        "selection_source": selection_source,
        "candidate_tsv": candidate_tsv,
        "output_tsv": output_tsv,
        "candidate_rows": int(len(candidate)),
        "reconstructed_rows": int(len(reconstructed)),
        "unique_reconstructed_ids": int(len(selected_ids)),
        "selector_scores": _score_summary(selector_scores, selected_ids),
    }

    if official_tsv:
        official = _read_table(official_tsv)
        official_ids = set(official["index"].astype(str))
        report.update({
            "official_tsv": official_tsv,
            "official_rows": int(len(official)),
            "index_set_matches_official": bool(selected_ids == official_ids),
            "row_order_matches_official": bool(
                selected_ids_ordered == official["index"].astype(str).tolist()
            ),
            "missing_official_ids": sorted(official_ids - selected_ids)[:20],
            "extra_reconstructed_ids": sorted(selected_ids - official_ids)[:20],
        })
        if selected_ids == official_ids:
            report["status"] = "matched_official_split"

    if report_json:
        _write_json(report_json, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reconstruct Bench-C from the released candidate pool and split provenance"
    )
    parser.add_argument("--candidate-tsv", required=True)
    parser.add_argument("--selector-scores", default=None)
    parser.add_argument("--official-tsv", default=None)
    parser.add_argument("--output-tsv", required=True)
    parser.add_argument("--report-json", default=None)
    args = parser.parse_args()

    report = reconstruct_bench_c(
        candidate_tsv=args.candidate_tsv,
        selector_scores=args.selector_scores,
        official_tsv=args.official_tsv,
        output_tsv=args.output_tsv,
        report_json=args.report_json,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
