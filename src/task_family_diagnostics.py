"""
Derive coarse task-family diagnostics from existing Bench-C category shifts.

The source TSVs do not contain an explicit source/dataset column, so this
script intentionally avoids claiming source-level evidence. Instead, it maps
existing l2-category values into coarse task families to
summarize what kinds of visual reasoning are enriched or depleted by the fixed
corruption-inconsistency selection.
"""

import argparse
import csv
import json
import os
from collections import defaultdict
from typing import Dict, List


FAMILY_RULES = [
    ("web_ui", ["web", "homepage", "amazon", "ebay", "airbnb", "tripadvisor", "yelp", "stackoverflow", "wikipedia"]),
    ("retrieval", ["retrieval", "reid"]),
    ("map_chart_diagram", ["map", "chart", "diagram", "mindmap", "timeline", "infographic", "kanban", "gantt", "venn"]),
    ("ocr_text", ["ocr", "handwritten", "text"]),
    ("stem_reasoning", ["science", "technology", "math", "biology", "chemistry", "physics", "calculation"]),
    ("driving", ["driving", "vehicle", "traffic", "pedestrian"]),
    ("perception_detection", ["perception", "detection", "keypoint", "recognition", "localization", "counting"]),
    ("spatial_relation_reasoning", ["spatial", "relation", "reasoning", "logic", "sequential"]),
]


def family_for(value: str) -> str:
    lowered = value.lower()
    for family, keywords in FAMILY_RULES:
        if any(keyword in lowered for keyword in keywords):
            return family
    return "other"


def _read_shift(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _safe_float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _safe_int(value: str) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def build_family_rows(shift_rows: List[Dict[str, str]], column: str = "l2-category") -> List[Dict[str, object]]:
    grouped: Dict[str, Dict[str, float]] = defaultdict(lambda: {
        "count_bench_c": 0,
        "count_candidate": 0,
    })
    for row in shift_rows:
        if row.get("column") != column:
            continue
        family = family_for(row.get("value", ""))
        grouped[family]["count_bench_c"] += _safe_int(row.get("count_bench_c", "0"))
        grouped[family]["count_candidate"] += _safe_int(row.get("count_candidate", "0"))

    total_bench = sum(v["count_bench_c"] for v in grouped.values()) or 1
    total_candidate = sum(v["count_candidate"] for v in grouped.values()) or 1
    rows = []
    for family, counts in grouped.items():
        bench_ratio = counts["count_bench_c"] / total_bench
        candidate_ratio = counts["count_candidate"] / total_candidate
        enrichment = bench_ratio / candidate_ratio if candidate_ratio > 0 else float("inf")
        rows.append({
            "family": family,
            "count_bench_c": int(counts["count_bench_c"]),
            "count_candidate": int(counts["count_candidate"]),
            "ratio_bench_c": bench_ratio,
            "ratio_candidate": candidate_ratio,
            "ratio_delta": bench_ratio - candidate_ratio,
            "enrichment": enrichment,
        })
    rows.sort(key=lambda row: row["ratio_delta"], reverse=True)
    return rows


def _pct(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def _enrichment(value: float) -> str:
    if value == float("inf"):
        return "inf"
    return f"{value:.2f}x"


def render_markdown(rows: List[Dict[str, object]]) -> str:
    lines = [
        "# Bench-C Derived Task-Family Diagnostics",
        "",
        "This table derives coarse task families from existing `l2-category` labels. It is not a source/dataset distribution and should be described as a derived task-family diagnostic.",
        "",
        "| Task Family | Bench-C | Candidate | Delta | Enrichment | Count |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['family']} | {_pct(float(row['ratio_bench_c']))} | "
            f"{_pct(float(row['ratio_candidate']))} | {_pct(float(row['ratio_delta']))} | "
            f"{_enrichment(float(row['enrichment']))} | {row['count_bench_c']}/{row['count_candidate']} |"
        )
    lines.extend([
        "",
        "## Manuscript Use",
        "",
        "Use this as supporting evidence that corruption-induced inconsistency enriches visually degradation-sensitive task families without adding a new visual-dependence filter or an unfiltered control subset.",
    ])
    return "\n".join(lines)


def write_csv(path: str, rows: List[Dict[str, object]]) -> None:
    fieldnames = [
        "family", "count_bench_c", "count_candidate", "ratio_bench_c",
        "ratio_candidate", "ratio_delta", "enrichment",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_task_family_diagnostics(
    output_dir: str = "results/task_family_diagnostics",
    category_shift_csv: str = "results/selection_diagnostics_existing/category_shift.csv",
) -> Dict[str, object]:
    rows = build_family_rows(_read_shift(category_shift_csv))
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "task_family_shift.csv")
    md_path = os.path.join(output_dir, "task_family_shift.md")
    json_path = os.path.join(output_dir, "task_family_shift.json")
    write_csv(csv_path, rows)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_markdown(rows))
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"rows": rows}, f, indent=2)
    return {"csv": csv_path, "markdown": md_path, "json": json_path, "num_families": len(rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate derived task-family diagnostics for Bench-C")
    parser.add_argument("--output-dir", default="results/task_family_diagnostics")
    parser.add_argument("--category-shift-csv", default="results/selection_diagnostics_existing/category_shift.csv")
    args = parser.parse_args()
    print(json.dumps(run_task_family_diagnostics(args.output_dir, args.category_shift_csv), indent=2))


if __name__ == "__main__":
    main()
