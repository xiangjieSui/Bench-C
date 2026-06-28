"""
Prepare a small fixed-split TSV for black-box sampling pilots.

The output is a cost-control input for API evaluation only. It is sampled from
the existing Bench-C TSV and must not be described as a new benchmark subset or
as a replacement for the official 849-question split.
"""

import argparse
import json
import os
from typing import Dict

import pandas as pd


def _read_tsv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def _balanced_sample(df: pd.DataFrame, size: int, stratify_col: str, seed: int) -> pd.DataFrame:
    if stratify_col not in df.columns or size >= len(df):
        return df.sample(n=min(size, len(df)), random_state=seed).sort_values("index")

    groups = [(name, group.sample(frac=1.0, random_state=seed)) for name, group in df.groupby(stratify_col)]
    groups.sort(key=lambda item: str(item[0]))
    selected_indices = []
    cursor = 0
    while len(selected_indices) < size and groups:
        next_groups = []
        for name, group in groups:
            if cursor < len(group) and len(selected_indices) < size:
                selected_indices.append(group.index[cursor])
            if cursor + 1 < len(group):
                next_groups.append((name, group))
        groups = next_groups
        cursor += 1
    return df.loc[selected_indices].sort_values("index")


def prepare_blackbox_pilot(
    bench_tsv: str,
    output_tsv: str,
    size: int = 100,
    seed: int = 0,
    stratify_col: str = "category",
    report_json: str = "results/blackbox/blackbox_pilot_report.json",
) -> Dict[str, object]:
    """Create a deterministic black-box pilot TSV from the fixed Bench-C split."""
    df = _read_tsv(bench_tsv)
    if "index" not in df.columns:
        raise ValueError(f"{bench_tsv} must contain an index column")
    size = min(max(int(size), 1), len(df))
    subset = _balanced_sample(df, size, stratify_col, seed)

    os.makedirs(os.path.dirname(output_tsv) or ".", exist_ok=True)
    subset.to_csv(output_tsv, sep="\t", index=False)

    report = {
        "status": "ready",
        "bench_tsv": bench_tsv,
        "output_tsv": output_tsv,
        "official_bench_c_rows": int(len(df)),
        "pilot_rows": int(len(subset)),
        "seed": int(seed),
        "stratify_col": stratify_col if stratify_col in df.columns else None,
        "unique_categories": int(subset[stratify_col].nunique()) if stratify_col in subset.columns else None,
        "note": "Cost-control API pilot sampled from the fixed Bench-C split; not a new official benchmark subset.",
    }
    if report_json:
        os.makedirs(os.path.dirname(report_json) or ".", exist_ok=True)
        with open(report_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a fixed-split Bench-C TSV for black-box sampling pilots")
    parser.add_argument("--bench-tsv", default="data/bench_c/bench_c.tsv")
    parser.add_argument("--output-tsv", default="results/blackbox/bench_c_blackbox_pilot.tsv")
    parser.add_argument("--size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stratify-col", default="category")
    parser.add_argument("--report-json", default="results/blackbox/blackbox_pilot_report.json")
    args = parser.parse_args()
    print(json.dumps(prepare_blackbox_pilot(
        bench_tsv=args.bench_tsv,
        output_tsv=args.output_tsv,
        size=args.size,
        seed=args.seed,
        stratify_col=args.stratify_col,
        report_json=args.report_json,
    ), indent=2))


if __name__ == "__main__":
    main()
