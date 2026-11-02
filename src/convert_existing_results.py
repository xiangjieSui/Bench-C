"""
Convert existing Bench-C result files into src.summary prediction CSVs.

Use this after ``src.inspect_existing_results`` and a small mapping JSON have
identified the columns/path convention of an external result folder. The
converter does not run models. It only reshapes existing option-wise logits or
probabilities into the canonical ``Index, QuestionType, GT, Pred, A-E`` schema.
"""

import argparse
import csv
import json
import os
import re
from pathlib import Path
from typing import Dict, List

try:
    from .metrics import logits_to_probs
except ImportError:  # pragma: no cover - supports direct script execution
    from metrics import logits_to_probs


OPTION_LABELS = ["A", "B", "C", "D", "E"]
OUTPUT_COLUMNS = ["Index", "QuestionType", "GT", "Pred", *OPTION_LABELS]
SUPPORTED_SUFFIXES = {".csv", ".tsv", ".json", ".jsonl"}


def _read_json_records(path: str) -> List[Dict]:
    if path.lower().endswith(".jsonl"):
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        return rows
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    if isinstance(payload, dict):
        for key in ["per_sample", "samples", "results", "data", "rows"]:
            if isinstance(payload.get(key), list):
                return [row for row in payload[key] if isinstance(row, dict)]
        return [payload]
    return []


def _read_records(path: str) -> List[Dict]:
    suffix = Path(path).suffix.lower()
    if suffix in {".json", ".jsonl"}:
        return _read_json_records(path)
    sep = "\t" if suffix == ".tsv" else ","
    with open(path, "r", encoding="utf-8", newline="") as f:
        return [dict(row) for row in csv.DictReader(f, delimiter=sep)]


def _candidate_files(root: str, max_files: int = 100000) -> List[str]:
    path = Path(root)
    if path.is_file():
        return [str(path)]
    files = []
    for item in sorted(path.rglob("*")):
        if item.is_file() and item.suffix.lower() in SUPPORTED_SUFFIXES:
            files.append(str(item))
            if len(files) >= max_files:
                break
    return files


def _load_mapping(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _get(row: Dict, column: str, default: str = "") -> str:
    if not column:
        return default
    return str(row.get(column, default)).strip()


def _normalize_label(value: str) -> str:
    label = str(value or "").strip().upper()
    return label if label in OPTION_LABELS else ""


def _metadata_from_path(path: str, input_root: str, mapping: Dict) -> Dict[str, str]:
    meta: Dict[str, str] = {}
    try:
        rel = str(Path(path).resolve().relative_to(Path(input_root).resolve()))
    except Exception:
        rel = path
    regex = mapping.get("path_regex", "")
    if regex:
        match = re.search(regex, rel)
        if match:
            meta.update({key: str(value) for key, value in match.groupdict().items()})
    if "model" not in meta:
        parts = Path(rel).parts
        if len(parts) > 1:
            meta["model"] = parts[0]
    return meta


def _choice_count(row: Dict, mapping: Dict) -> int:
    col = mapping.get("question_type_column", "")
    if col:
        match = re.search(r"(\d+)", _get(row, col))
        if match:
            return max(2, min(5, int(match.group(1))))
    option_columns = mapping.get("option_columns", {})
    available = sum(1 for label in OPTION_LABELS if option_columns.get(label))
    return max(2, min(5, available or int(mapping.get("default_choice_count", 5))))


def _parse_distribution_value(value: str) -> Dict[str, float]:
    if not value:
        return {}
    try:
        payload = json.loads(value)
    except json.JSONDecodeError:
        return {}
    if not isinstance(payload, dict):
        return {}
    out = {}
    for label in OPTION_LABELS:
        if label in payload:
            try:
                out[label] = float(payload[label])
            except (TypeError, ValueError):
                pass
    return out


def _softmax(values: Dict[str, float], labels: List[str]) -> Dict[str, float]:
    if not values:
        return {}
    if not labels:
        return {}
    probs = logits_to_probs([values.get(label, float("-inf")) for label in labels])
    return {label: float(prob) for label, prob in zip(labels, probs)}


def _normalize(values: Dict[str, float], labels: List[str]) -> Dict[str, float]:
    clipped = {label: max(0.0, values.get(label, 0.0)) for label in labels}
    total = sum(clipped.values())
    if total <= 0:
        return {label: 1.0 / len(labels) for label in labels}
    return {label: clipped[label] / total for label in labels}


def _option_values(row: Dict, mapping: Dict, labels: List[str]) -> Dict[str, float]:
    option_columns = mapping.get("option_columns", {})
    distribution_column = mapping.get("distribution_column", "")
    raw: Dict[str, float] = {}
    if distribution_column:
        raw = _parse_distribution_value(_get(row, distribution_column))
    for label in labels:
        col = option_columns.get(label, "")
        if not col:
            continue
        try:
            raw[label] = float(_get(row, col))
        except ValueError:
            continue
    if mapping.get("option_mode", "probabilities").lower() == "logits":
        return _softmax(raw, labels)
    return _normalize(raw, labels)


def _metadata_value(row: Dict, path_meta: Dict[str, str], mapping: Dict, key: str, default: str = "") -> str:
    literal = mapping.get(f"{key}_literal", "")
    if literal != "":
        return str(literal)
    column = mapping.get(f"{key}_column", "")
    value = _get(row, column)
    if value:
        return value
    return path_meta.get(key, default)


def convert_existing_results(
    input_root: str,
    mapping_json: str,
    output_root: str = "results/model_predictions",
    max_files: int = 100000,
) -> Dict[str, object]:
    mapping = _load_mapping(mapping_json)
    converted_files: Dict[str, List[Dict[str, str]]] = {}
    errors: List[Dict[str, str]] = []
    input_files = _candidate_files(input_root, max_files)

    for path in input_files:
        path_meta = _metadata_from_path(path, input_root, mapping)
        try:
            rows = _read_records(path)
        except Exception as exc:
            errors.append({"file": path, "error": str(exc)})
            continue
        for row_number, row in enumerate(rows, start=1):
            try:
                model = _metadata_value(row, path_meta, mapping, "model")
                distortion = _metadata_value(row, path_meta, mapping, "distortion")
                severity = _metadata_value(row, path_meta, mapping, "severity")
                if not model or not distortion or severity == "":
                    raise ValueError("missing model/distortion/severity metadata")
                k = _choice_count(row, mapping)
                labels = OPTION_LABELS[:k]
                probs = _option_values(row, mapping, labels)
                if not probs:
                    raise ValueError("missing option values after mapping")
                pred = _normalize_label(_get(row, mapping.get("pred_column", ""))) or max(probs, key=probs.get)
                out = {
                    "Index": _get(row, mapping.get("index_column", "")),
                    "QuestionType": f"{k}-choice",
                    "GT": _normalize_label(_get(row, mapping.get("gt_column", ""))),
                    "Pred": pred,
                }
                for label in OPTION_LABELS:
                    out[label] = f"{probs.get(label, 0.0):.10g}" if label in labels else ""
                target = os.path.join(output_root, model, distortion, f"{model}_{distortion}_{severity}.csv")
                converted_files.setdefault(target, []).append(out)
            except Exception as exc:
                errors.append({"file": path, "row": str(row_number), "error": str(exc)})

    written = []
    for target, rows in sorted(converted_files.items()):
        os.makedirs(os.path.dirname(target), exist_ok=True)
        rows.sort(key=lambda item: item["Index"])
        with open(target, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        written.append({"path": target, "rows": len(rows)})

    return {
        "input_root": input_root,
        "mapping_json": mapping_json,
        "output_root": output_root,
        "input_files": len(input_files),
        "written_files": len(written),
        "written_rows": sum(item["rows"] for item in written),
        "error_count": len(errors),
        "written": written,
        "errors": errors,
    }


def write_report(result: Dict[str, object], output_dir: str) -> Dict[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, "existing_result_conversion.json")
    md_path = os.path.join(output_dir, "existing_result_conversion.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    lines = [
        "# Existing Result Conversion",
        "",
        f"Input files: {result['input_files']}.",
        f"Written prediction CSVs: {result['written_files']}.",
        f"Written rows: {result['written_rows']}.",
        f"Errors: {result['error_count']}.",
        "",
        "## Written Files",
        "",
        "| Rows | Path |",
        "|---:|---|",
    ]
    for item in result["written"][:200]:
        lines.append(f"| {item['rows']} | `{item['path']}` |")
    if result["errors"]:
        lines.extend(["", "## Errors", "", "| File | Row | Error |", "|---|---:|---|"])
        for item in result["errors"][:200]:
            lines.append(f"| `{item.get('file', '')}` | {item.get('row', '-')} | {item.get('error', '')} |")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return {"json": json_path, "markdown": md_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert existing Bench-C result files to prediction CSVs")
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--mapping-json", required=True)
    parser.add_argument("--output-root", default="results/model_predictions")
    parser.add_argument("--report-dir", default="results/existing_result_conversion")
    parser.add_argument("--max-files", type=int, default=100000)
    args = parser.parse_args()
    result = convert_existing_results(args.input_root, args.mapping_json, args.output_root, args.max_files)
    report = write_report(result, args.report_dir)
    print(json.dumps({**report, "summary": {k: result[k] for k in ["input_files", "written_files", "written_rows", "error_count"]}}, indent=2))


if __name__ == "__main__":
    main()
