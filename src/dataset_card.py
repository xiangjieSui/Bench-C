"""
Generate a Bench-C dataset/release card from local TSV files.

The script intentionally uses only the Python standard library so it can run in
the base environment even when pandas/pyarrow are unavailable. It summarizes
the fixed Bench-C scope, TSV schemas, category coverage, 19-corruption
protocol, and release/usage notes for the repository README.
"""

import argparse
import ast
import csv
import json
import os
import sys
from collections import Counter
from typing import Dict, List, Sequence


def read_tsv(path: str) -> List[Dict[str, str]]:
    csv.field_size_limit(sys.maxsize)
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def read_all_distortions(pipeline_path: str = "src/corruption/pipeline.py") -> List[str]:
    """Parse ALL_DISTORTIONS from the pipeline source without importing pandas."""
    with open(pipeline_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read())
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = [target.id for target in node.targets if isinstance(target, ast.Name)]
            if "ALL_DISTORTIONS" in names:
                value = ast.literal_eval(node.value)
                return [str(item) for item in value]
    raise ValueError(f"ALL_DISTORTIONS not found in {pipeline_path}")


def count_column(rows: Sequence[Dict[str, str]], column: str, limit: int = 20) -> List[Dict[str, object]]:
    counts = Counter((row.get(column) or "unknown").strip() or "unknown" for row in rows)
    total = float(len(rows)) if rows else 1.0
    return [
        {"value": value, "count": count, "ratio": count / total}
        for value, count in counts.most_common(limit)
    ]


def summarize_fields(rows: Sequence[Dict[str, str]]) -> List[str]:
    if not rows:
        return []
    return list(rows[0].keys())


def build_card(
    candidate_tsv: str,
    bench_tsv: str,
    pipeline_path: str,
    severity_levels: Sequence[int],
) -> Dict[str, object]:
    candidates = read_tsv(candidate_tsv)
    bench = read_tsv(bench_tsv)
    distortions = read_all_distortions(pipeline_path)
    return {
        "name": "Bench-C",
        "purpose": "Diagnostic testbed for VLM visual-corruption robustness under a fixed MCQ protocol.",
        "candidate_tsv": candidate_tsv,
        "bench_tsv": bench_tsv,
        "candidate_rows": len(candidates),
        "bench_rows": len(bench),
        "fields": summarize_fields(bench),
        "official_distortions": distortions,
        "num_official_distortions": len(distortions),
        "severity_levels": list(severity_levels),
        "num_severity_levels": len(severity_levels),
        "category_top": count_column(bench, "category"),
        "l2_category_top": count_column(bench, "l2-category"),
        "release_notes": [
            "The official Bench-C set is fixed at 849 questions and 19 single corruptions.",
            "Mixed/task-oriented recipes in the code are exploratory and are not part of the main testbed definition.",
            "Bench-C is a compact diagnostic testbed, not a broad general-purpose leaderboard.",
            "Check the licenses of the original source benchmarks and image payloads before redistribution.",
            "Model predictions, API outputs, and black-box samples may be subject to the corresponding model provider terms.",
        ],
    }


def render_markdown(card: Dict[str, object]) -> str:
    lines = [
        "# Bench-C Dataset Card",
        "",
        "## Scope",
        "",
        f"- Dataset: {card['name']}",
        f"- Purpose: {card['purpose']}",
        f"- Candidate pool: {card['candidate_rows']} questions",
        f"- Official Bench-C split: {card['bench_rows']} questions",
        f"- Official corruptions: {card['num_official_distortions']} single corruptions",
        f"- Severity levels: {', '.join(map(str, card['severity_levels']))}",
        "",
        "The official Bench-C testbed keeps the question set and the 19 single-corruption protocol fixed. "
        "Additional analyses should use the fixed split and protocol for comparability.",
        "",
        "## Files",
        "",
        f"- Candidate TSV: `{card['candidate_tsv']}`",
        f"- Bench-C TSV: `{card['bench_tsv']}`",
        "- Image payload: see the Google Drive links in `README.md`",
        "",
        "## TSV Fields",
        "",
        ", ".join(f"`{field}`" for field in card["fields"]),
        "",
        "## Official 19 Corruptions",
        "",
        ", ".join(f"`{item}`" for item in card["official_distortions"]),
        "",
        "## Top Categories",
        "",
        "| Category | Count | Ratio |",
        "|---|---:|---:|",
    ]
    for row in card["category_top"][:12]:
        lines.append(f"| {row['value']} | {row['count']} | {100.0 * float(row['ratio']):.2f}% |")

    lines.extend([
        "",
        "## Top L2 Categories",
        "",
        "| L2 Category | Count | Ratio |",
        "|---|---:|---:|",
    ])
    for row in card["l2_category_top"][:12]:
        lines.append(f"| {row['value']} | {row['count']} | {100.0 * float(row['ratio']):.2f}% |")

    lines.extend([
        "",
        "## Usage And Release Notes",
        "",
    ])
    for note in card["release_notes"]:
        lines.append(f"- {note}")

    lines.extend([
        "",
        "## Recommended Citation/Reporting",
        "",
        "When reporting Bench-C results, state the model version, prompt format, corruption list, severity levels, "
        "whether option probabilities come from logits or sampling, and the exact metric aggregation procedure.",
    ])
    return "\n".join(lines)


def run_dataset_card(
    output_dir: str = "docs",
    candidate_tsv: str = "data/candidate_sets/candidate_sets.tsv",
    bench_tsv: str = "data/bench_c/bench_c.tsv",
    pipeline_path: str = "src/corruption/pipeline.py",
    severity_levels: Sequence[int] = (1, 2, 3, 4, 5),
) -> Dict[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    card = build_card(candidate_tsv, bench_tsv, pipeline_path, severity_levels)
    md_path = os.path.join(output_dir, "bench_c_dataset_card.md")
    json_path = os.path.join(output_dir, "bench_c_dataset_card.json")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_markdown(card))
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(card, f, indent=2)
    return {"markdown": md_path, "json": json_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Bench-C dataset/release card")
    parser.add_argument("--output-dir", default="docs")
    parser.add_argument("--candidate-tsv", default="data/candidate_sets/candidate_sets.tsv")
    parser.add_argument("--bench-tsv", default="data/bench_c/bench_c.tsv")
    parser.add_argument("--pipeline", default="src/corruption/pipeline.py")
    parser.add_argument("--levels", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    args = parser.parse_args()
    print(json.dumps(run_dataset_card(
        output_dir=args.output_dir,
        candidate_tsv=args.candidate_tsv,
        bench_tsv=args.bench_tsv,
        pipeline_path=args.pipeline,
        severity_levels=args.levels,
    ), indent=2))


if __name__ == "__main__":
    main()
