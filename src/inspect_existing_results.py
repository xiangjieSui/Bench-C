"""
Inspect existing Bench-C model-result files before conversion.

This helper is for release workflows where model outputs already exist outside
the generated experiment folders. It scans CSV/JSON/JSONL files,
infers whether they contain sample ids, labels, predictions, and option-wise
logits/probabilities, and writes a schema report. It does not run models and
does not modify benchmark data.
"""

import argparse
import csv
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List


OPTION_LABELS = ["A", "B", "C", "D", "E"]
SUPPORTED_SUFFIXES = {".csv", ".tsv", ".json", ".jsonl"}
INDEX_ALIASES = ["Index", "index", "id", "sample_id", "question_id"]
GT_ALIASES = ["GT", "gt", "answer", "gt_label", "label", "target"]
PRED_ALIASES = ["Pred", "pred", "prediction", "pred_label", "response_label"]
DISTORTION_ALIASES = ["distortion", "corruption", "corruption_type"]
SEVERITY_ALIASES = ["severity", "level"]
MODEL_ALIASES = ["model", "model_name"]


@dataclass
class FileInspection:
    path: str
    status: str
    rows: int
    columns: List[str]
    index_column: str
    gt_column: str
    pred_column: str
    option_columns: List[str]
    distribution_column: str
    distortion_column: str
    severity_column: str
    model_column: str
    inferred_model: str
    issues: List[str]


def _candidate_files(root: str, max_files: int) -> List[str]:
    path = Path(root)
    if path.is_file():
        return [str(path)]
    files: List[str] = []
    for item in sorted(path.rglob("*")):
        if item.is_file() and item.suffix.lower() in SUPPORTED_SUFFIXES:
            files.append(str(item))
            if len(files) >= max_files:
                break
    return files


def _read_json_records(path: str) -> List[Dict]:
    if path.lower().endswith(".jsonl"):
        records = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in ["per_sample", "samples", "results", "data", "rows"]:
            if isinstance(payload.get(key), list):
                return [item for item in payload[key] if isinstance(item, dict)]
        return [payload]
    return []


def _read_table(path: str, max_rows: int) -> List[Dict]:
    suffix = Path(path).suffix.lower()
    if suffix in {".json", ".jsonl"}:
        return _read_json_records(path)[:max_rows]
    sep = "\t" if suffix == ".tsv" else ","
    rows: List[Dict] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=sep)
        for row in reader:
            rows.append(dict(row))
            if len(rows) >= max_rows:
                break
    return rows


def _find_alias(columns: Iterable[str], aliases: List[str]) -> str:
    cols = list(columns)
    lowered = {col.lower(): col for col in cols}
    for alias in aliases:
        if alias.lower() in lowered:
            return lowered[alias.lower()]
    return ""


def _find_option_columns(columns: Iterable[str]) -> List[str]:
    cols = list(columns)
    lowered = {col.lower(): col for col in cols}
    direct = [lowered[label.lower()] for label in OPTION_LABELS if label.lower() in lowered]
    if len(direct) >= 2:
        return direct

    found = []
    for label in OPTION_LABELS:
        candidates = [
            f"logit_{label}",
            f"{label}_logit",
            f"prob_{label}",
            f"{label}_prob",
            f"score_{label}",
            f"{label}_score",
            f"option_{label}",
            f"{label}",
        ]
        for candidate in candidates:
            if candidate.lower() in lowered:
                found.append(lowered[candidate.lower()])
                break
    return found


def _find_distribution_column(columns: Iterable[str]) -> str:
    aliases = [
        "option_distribution",
        "option_logits",
        "option_logit",
        "logits",
        "option_probs",
        "probabilities",
        "scores",
    ]
    return _find_alias(columns, aliases)


def _infer_model_from_path(path: str, root: str) -> str:
    try:
        rel = Path(path).resolve().relative_to(Path(root).resolve())
        if len(rel.parts) > 1:
            return rel.parts[0]
    except Exception:
        pass
    stem = Path(path).stem
    for token in ["clean", "bench", "result", "prediction", "logit"]:
        stem = stem.replace(token, "")
    return stem.strip("_-.") or Path(path).parent.name


def inspect_file(path: str, root: str, max_rows: int = 200) -> FileInspection:
    issues: List[str] = []
    try:
        rows = _read_table(path, max_rows)
    except Exception as exc:
        return FileInspection(path, "unreadable", 0, [], "", "", "", [], "", "", "", "", "", [str(exc)])

    columns = [str(col) for col in rows[0].keys()] if rows else []
    index_col = _find_alias(columns, INDEX_ALIASES)
    gt_col = _find_alias(columns, GT_ALIASES)
    pred_col = _find_alias(columns, PRED_ALIASES)
    option_cols = _find_option_columns(columns)
    dist_col = _find_distribution_column(columns)
    distortion_col = _find_alias(columns, DISTORTION_ALIASES)
    severity_col = _find_alias(columns, SEVERITY_ALIASES)
    model_col = _find_alias(columns, MODEL_ALIASES)
    inferred_model = ""
    if model_col and rows:
        inferred_model = str(rows[0].get(model_col, "")).strip()
    if not inferred_model:
        inferred_model = _infer_model_from_path(path, root)

    if not index_col:
        issues.append("missing sample index column")
    if not gt_col:
        issues.append("missing ground-truth label column")
    if not pred_col:
        issues.append("missing prediction label column")
    if len(option_cols) < 2 and not dist_col:
        issues.append("missing option-wise logits/probabilities")
    if not distortion_col:
        issues.append("missing distortion/corruption column or path convention")
    if not severity_col:
        issues.append("missing severity/level column or path convention")

    status = "ready_like" if not issues else "needs_mapping"
    return FileInspection(
        path=path,
        status=status,
        rows=int(len(rows)),
        columns=columns,
        index_column=index_col,
        gt_column=gt_col,
        pred_column=pred_col,
        option_columns=option_cols,
        distribution_column=dist_col,
        distortion_column=distortion_col,
        severity_column=severity_col,
        model_column=model_col,
        inferred_model=inferred_model,
        issues=issues,
    )


def summarize(inspections: List[FileInspection]) -> Dict[str, object]:
    models = sorted(set(item.inferred_model for item in inspections if item.inferred_model))
    return {
        "files": len(inspections),
        "ready_like": sum(1 for item in inspections if item.status == "ready_like"),
        "needs_mapping": sum(1 for item in inspections if item.status == "needs_mapping"),
        "unreadable": sum(1 for item in inspections if item.status == "unreadable"),
        "inferred_models": models,
        "inferred_model_count": len(models),
    }


def render_markdown(root: str, inspections: List[FileInspection]) -> str:
    summary = summarize(inspections)
    lines = [
        "# Existing Bench-C Result Inspection",
        "",
        "This report inspects existing model-result files for compatibility with the Bench-C paper analysis pipeline. It does not run models.",
        "",
        f"Input root: `{root}`",
        f"Files inspected: {summary['files']}; ready-like: {summary['ready_like']}; needs mapping: {summary['needs_mapping']}; unreadable: {summary['unreadable']}.",
        f"Inferred models: {summary['inferred_model_count']}.",
        "",
        "## Required Target Schema",
        "",
        "`src.summary` expects per-model/per-distortion/per-severity CSVs with columns: `Index`, `QuestionType`, `GT`, `Pred`, `A`, `B`, `C`, `D`, `E`.",
        "",
        "## File Summary",
        "",
        "| Status | Rows | Model | File | Index | GT | Pred | Options/Distribution | Distortion | Severity | Issues |",
        "|---|---:|---|---|---|---|---|---|---|---|---|",
    ]
    for item in inspections:
        options = ", ".join(item.option_columns) if item.option_columns else item.distribution_column or "-"
        issues = "<br>".join(item.issues) if item.issues else "-"
        lines.append(
            f"| {item.status} | {item.rows} | {item.inferred_model or '-'} | `{item.path}` | "
            f"{item.index_column or '-'} | {item.gt_column or '-'} | {item.pred_column or '-'} | "
            f"{options} | {item.distortion_column or '-'} | {item.severity_column or '-'} | {issues} |"
        )
    lines.extend([
        "",
        "## Next Step",
        "",
        "If files are `ready_like`, convert them into `results/model_predictions/<model>/<distortion>/<model>_<distortion>_<severity>.csv`. If files are `needs_mapping`, provide the listed column mapping before conversion.",
    ])
    return "\n".join(lines)


def run_inspection(
    input_root: str,
    output_dir: str = "results/existing_result_inspection",
    max_files: int = 200,
    max_rows: int = 200,
) -> Dict[str, object]:
    files = _candidate_files(input_root, max_files)
    inspections = [inspect_file(path, input_root, max_rows=max_rows) for path in files]
    os.makedirs(output_dir, exist_ok=True)
    md_path = os.path.join(output_dir, "existing_result_inspection.md")
    json_path = os.path.join(output_dir, "existing_result_inspection.json")
    csv_path = os.path.join(output_dir, "existing_result_inspection.csv")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_markdown(input_root, inspections))
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "input_root": input_root,
            "summary": summarize(inspections),
            "files": [asdict(item) for item in inspections],
        }, f, indent=2)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fields = list(asdict(inspections[0]).keys()) if inspections else ["path", "status"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in inspections:
            row = asdict(item)
            row["columns"] = json.dumps(row["columns"])
            row["option_columns"] = json.dumps(row["option_columns"])
            row["issues"] = json.dumps(row["issues"])
            writer.writerow(row)
    return {
        "markdown": md_path,
        "json": json_path,
        "csv": csv_path,
        "summary": summarize(inspections),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect existing Bench-C result files")
    parser.add_argument("--input-root", required=True, help="Existing result file or directory to inspect")
    parser.add_argument("--output-dir", default="results/existing_result_inspection")
    parser.add_argument("--max-files", type=int, default=200)
    parser.add_argument("--max-rows", type=int, default=200)
    args = parser.parse_args()
    print(json.dumps(run_inspection(args.input_root, args.output_dir, args.max_files, args.max_rows), indent=2))


if __name__ == "__main__":
    main()
