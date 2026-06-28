"""
Convert evaluation outputs into src.summary-compatible prediction CSV files.

``src.evaluate`` writes JSON/CSV files with fields such as ``pred_label`` and
``option_distribution``. ``src.summary`` expects one CSV per model,
distortion, and severity with columns ``Index``, ``QuestionType``, ``GT``,
``Pred``, and option score/probability columns ``A``-``E``. This helper bridges
those formats without changing the fixed Bench-C benchmark.
"""

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

try:
    from .corruption.pipeline import ALL_DISTORTIONS
except ImportError:  # pragma: no cover - supports tests that import from src/ directly
    from corruption.pipeline import ALL_DISTORTIONS


OPTION_LABELS = ["A", "B", "C", "D", "E"]
OUTPUT_COLUMNS = ["Index", "QuestionType", "GT", "Pred", *OPTION_LABELS]
EXPECTED_SEVERITIES = [0, 1, 2, 3, 4, 5]


def _read_eval(path: str) -> pd.DataFrame:
    if path.lower().endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        rows = payload.get("per_sample", payload if isinstance(payload, list) else [])
        return pd.DataFrame(rows)
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _read_bench_tsv(path: Optional[str]) -> Dict[str, Dict[str, str]]:
    if not path:
        return {}
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    mapping: Dict[str, Dict[str, str]] = {}
    for _, row in df.iterrows():
        idx = str(row.get("index", "")).strip()
        if idx:
            mapping[idx] = {str(k): str(v) for k, v in row.to_dict().items()}
    return mapping


def _parse_distribution(value) -> Dict[str, float]:
    if isinstance(value, dict):
        raw = value
    elif isinstance(value, str) and value.strip():
        try:
            raw = json.loads(value)
        except json.JSONDecodeError:
            return {}
    else:
        return {}

    dist: Dict[str, float] = {}
    for key, val in raw.items():
        label = str(key).strip().upper()
        if label not in OPTION_LABELS:
            continue
        try:
            dist[label] = float(val)
        except (TypeError, ValueError):
            continue
    total = sum(max(0.0, val) for val in dist.values())
    if total > 0:
        dist = {key: max(0.0, val) / total for key, val in dist.items()}
    return dist


def _choice_count(row: Dict[str, str], bench_row: Dict[str, str]) -> int:
    choices = row.get("choices")
    if isinstance(choices, list) and choices:
        return min(5, max(2, len(choices)))
    if isinstance(choices, str) and choices.strip():
        try:
            parsed = json.loads(choices.replace("'", '"'))
            if isinstance(parsed, list) and parsed:
                return min(5, max(2, len(parsed)))
        except json.JSONDecodeError:
            pass

    option_count = sum(1 for label in OPTION_LABELS if str(bench_row.get(label, "")).strip())
    if option_count:
        return min(5, max(2, option_count))
    return 5


def _confidence_fallback(pred: str, confidence: str, choice_count: int) -> Dict[str, float]:
    try:
        conf = float(confidence)
    except (TypeError, ValueError):
        conf = 1.0
    conf = min(1.0, max(0.0, conf))
    labels = OPTION_LABELS[:choice_count]
    if pred not in labels:
        return {}
    remainder = max(0.0, 1.0 - conf)
    other = remainder / float(max(1, len(labels) - 1))
    return {label: (conf if label == pred else other) for label in labels}


def _normalize_label(value: str) -> str:
    label = str(value or "").strip().upper()
    return label if label in OPTION_LABELS else ""


def convert_eval_to_prediction_rows(
    eval_path: str,
    bench_tsv: Optional[str] = None,
    allow_confidence_fallback: bool = False,
) -> List[Dict[str, str]]:
    df = _read_eval(eval_path)
    bench = _read_bench_tsv(bench_tsv)
    rows: List[Dict[str, str]] = []
    missing_distribution: List[str] = []

    for _, item in df.iterrows():
        record = item.to_dict()
        idx = str(record.get("index", record.get("Index", ""))).strip()
        bench_row = bench.get(idx, {})
        gt = _normalize_label(record.get("gt_label", record.get("answer", bench_row.get("answer", ""))))
        pred = _normalize_label(record.get("pred_label", record.get("Pred", "")))
        choice_count = _choice_count(record, bench_row)

        dist = _parse_distribution(record.get("option_distribution", {}))
        if not dist and allow_confidence_fallback:
            dist = _confidence_fallback(pred, record.get("confidence", ""), choice_count)
        if not dist:
            missing_distribution.append(idx or f"row{len(rows) + 1}")
            continue

        out = {
            "Index": idx,
            "QuestionType": f"{choice_count}-choice",
            "GT": gt,
            "Pred": pred or max(dist, key=dist.get),
        }
        for label in OPTION_LABELS:
            out[label] = f"{dist.get(label, 0.0):.10g}" if label in OPTION_LABELS[:choice_count] else ""
        rows.append(out)

    if missing_distribution:
        preview = ", ".join(missing_distribution[:10])
        raise ValueError(
            "Missing option_distribution for "
            f"{len(missing_distribution)} rows ({preview}). "
            "Rerun evaluation with --distribution_mode auto/sampling or pass --allow-confidence-fallback for smoke tests."
        )
    return rows


def write_prediction_csv(rows: List[Dict[str, str]], output: str) -> None:
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def convert_eval_to_prediction_csv(
    eval_path: str,
    output: str,
    bench_tsv: Optional[str] = None,
    allow_confidence_fallback: bool = False,
) -> Dict[str, object]:
    rows = convert_eval_to_prediction_rows(
        eval_path=eval_path,
        bench_tsv=bench_tsv,
        allow_confidence_fallback=allow_confidence_fallback,
    )
    write_prediction_csv(rows, output)
    return {"output": output, "rows": len(rows), "columns": OUTPUT_COLUMNS}


def _find_eval_file(eval_root: str, model: str, distortion: str, severity: int) -> Optional[str]:
    root = Path(eval_root)
    candidates = [
        root / f"{distortion}_{severity}.json",
        root / f"{distortion}_{severity}.csv",
        root / f"{model}_{distortion}_{severity}.json",
        root / f"{model}_{distortion}_{severity}.csv",
        root / distortion / f"{severity}.json",
        root / distortion / f"{severity}.csv",
        root / distortion / f"{model}_{distortion}_{severity}.json",
        root / distortion / f"{model}_{distortion}_{severity}.csv",
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return None


def convert_eval_tree_to_prediction_tree(
    eval_root: str,
    model: str,
    output_root: str = "results/model_predictions",
    bench_tsv: Optional[str] = None,
    allow_confidence_fallback: bool = False,
    distortions: Optional[List[str]] = None,
    severities: Optional[List[int]] = None,
) -> Dict[str, object]:
    distortions = distortions or list(ALL_DISTORTIONS)
    severities = severities or list(EXPECTED_SEVERITIES)
    converted: List[Dict[str, object]] = []
    missing: List[str] = []
    errors: List[Dict[str, str]] = []

    for distortion in distortions:
        for severity in severities:
            eval_path = _find_eval_file(eval_root, model, distortion, severity)
            target = os.path.join(
                output_root,
                model,
                distortion,
                f"{model}_{distortion}_{severity}.csv",
            )
            if not eval_path:
                missing.append(f"{distortion}_{severity}")
                continue
            try:
                result = convert_eval_to_prediction_csv(
                    eval_path=eval_path,
                    output=target,
                    bench_tsv=bench_tsv,
                    allow_confidence_fallback=allow_confidence_fallback,
                )
                converted.append({
                    "distortion": distortion,
                    "severity": severity,
                    "eval": eval_path,
                    "output": target,
                    "rows": result["rows"],
                })
            except Exception as exc:
                errors.append({
                    "distortion": distortion,
                    "severity": str(severity),
                    "eval": eval_path,
                    "error": str(exc),
                })

    return {
        "model": model,
        "eval_root": eval_root,
        "output_root": output_root,
        "converted_count": len(converted),
        "missing_count": len(missing),
        "error_count": len(errors),
        "converted": converted,
        "missing": missing,
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert src.evaluate outputs to src.summary prediction CSV")
    parser.add_argument("--eval", help="Single evaluation JSON/CSV from src.evaluate")
    parser.add_argument("--output", help="Single output prediction CSV path")
    parser.add_argument("--eval-root", help="Directory containing evaluation files for batch conversion")
    parser.add_argument("--model", help="Model name for batch conversion output paths")
    parser.add_argument("--output-root", default="results/model_predictions", help="Prediction-tree output root for batch conversion")
    parser.add_argument("--bench-tsv", default=None, help="Optional Bench-C TSV for answer/options metadata")
    parser.add_argument(
        "--allow-confidence-fallback",
        action="store_true",
        help="Use pred_label/confidence to synthesize an approximate distribution when option_distribution is absent; use only for smoke tests.",
    )
    args = parser.parse_args()
    if args.eval_root:
        if not args.model:
            raise SystemExit("--model is required with --eval-root")
        print(json.dumps(convert_eval_tree_to_prediction_tree(
            eval_root=args.eval_root,
            model=args.model,
            output_root=args.output_root,
            bench_tsv=args.bench_tsv,
            allow_confidence_fallback=args.allow_confidence_fallback,
        ), indent=2))
        return
    if not args.eval or not args.output:
        raise SystemExit("single-file mode requires --eval and --output; batch mode requires --eval-root and --model")
    print(json.dumps(convert_eval_to_prediction_csv(
        eval_path=args.eval,
        output=args.output,
        bench_tsv=args.bench_tsv,
        allow_confidence_fallback=args.allow_confidence_fallback,
    ), indent=2))


if __name__ == "__main__":
    main()
