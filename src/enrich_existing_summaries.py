"""
Enrich existing Bench-C summary_by_distortion.csv files with per-sample metrics.

The user-provided ``results/model_prediction`` folders already contain
``summary_by_distortion.csv`` and per-sample diagnostic CSVs. Some aggregate
columns used by the paper metric comparison, such as top-1 consistency and
confidence shift, can be recovered from those per-sample files without running
model inference.
"""

import argparse
import glob
import json
import os
import re
from typing import Dict, List, Optional, Tuple

import pandas as pd


PER_SAMPLE_RE = re.compile(r"^(?P<distortion>.+)__sev(?P<severity>\d+)\.csv$")


def _parse_slot(path: str) -> Optional[Tuple[str, int]]:
    match = PER_SAMPLE_RE.match(os.path.basename(path))
    if not match:
        return None
    return match.group("distortion"), int(match.group("severity"))


def _per_sample_aggregates(per_sample_dir: str) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for path in sorted(glob.glob(os.path.join(per_sample_dir, "*.csv"))):
        slot = _parse_slot(path)
        if not slot:
            continue
        distortion, severity = slot
        df = pd.read_csv(path)
        row: Dict[str, object] = {
            "distortion": distortion,
            "severity": severity,
        }
        if {"pred_orig", "pred_deg"}.issubset(df.columns):
            row["mean_top1_consistency"] = (
                df["pred_orig"].astype(str) == df["pred_deg"].astype(str)
            ).mean()
        if {"conf_orig", "conf_deg"}.issubset(df.columns):
            row["mean_dConfidence"] = (
                pd.to_numeric(df["conf_deg"], errors="coerce")
                - pd.to_numeric(df["conf_orig"], errors="coerce")
            ).mean()
        if "pred_change_type" in df.columns:
            counts = df["pred_change_type"].astype(str).value_counts(normalize=True)
            for label in ["RR", "RW", "WR", "WW"]:
                row[f"rate_{label}"] = float(counts.get(label, 0.0))
        rows.append(row)
    return pd.DataFrame(rows)


def enrich_model(model_dir: str, output_root: str) -> Dict[str, object]:
    summary_path = os.path.join(model_dir, "summary_by_distortion.csv")
    per_sample_dir = os.path.join(model_dir, "per_sample")
    model = os.path.basename(os.path.abspath(model_dir))
    if not os.path.exists(summary_path):
        return {"model": model, "status": "missing_summary", "summary": summary_path}
    if not os.path.isdir(per_sample_dir):
        return {"model": model, "status": "missing_per_sample", "per_sample_dir": per_sample_dir}

    summary = pd.read_csv(summary_path)
    per_sample = _per_sample_aggregates(per_sample_dir)
    if per_sample.empty:
        return {"model": model, "status": "no_per_sample_slots", "per_sample_dir": per_sample_dir}

    summary["severity"] = pd.to_numeric(summary["severity"], errors="coerce").astype("Int64")
    merged = summary.merge(per_sample, on=["distortion", "severity"], how="left")
    out_dir = os.path.join(output_root, model)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "summary_by_distortion.csv")
    merged.to_csv(out_path, index=False)
    return {
        "model": model,
        "status": "ready",
        "input_summary": summary_path,
        "output_summary": out_path,
        "rows": int(len(merged)),
        "added_columns": [
            col for col in [
                "mean_top1_consistency", "mean_dConfidence",
                "rate_RR", "rate_RW", "rate_WR", "rate_WW",
            ]
            if col in merged.columns
        ],
    }


def enrich_all(
    input_root: str = "results/model_prediction",
    output_root: str = "results/model_prediction_enriched",
    report_json: str = "results/model_prediction_enriched_report.json",
) -> Dict[str, object]:
    model_dirs = sorted(
        path for path in glob.glob(os.path.join(input_root, "*"))
        if os.path.isdir(path)
    )
    results = [enrich_model(path, output_root) for path in model_dirs]
    report = {
        "input_root": input_root,
        "output_root": output_root,
        "models": results,
        "ready_models": sum(1 for item in results if item.get("status") == "ready"),
        "total_models": len(results),
    }
    if report_json:
        os.makedirs(os.path.dirname(report_json) or ".", exist_ok=True)
        with open(report_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Enrich existing Bench-C summaries from per-sample diagnostics")
    parser.add_argument("--input-root", default="results/model_prediction")
    parser.add_argument("--output-root", default="results/model_prediction_enriched")
    parser.add_argument("--report-json", default="results/model_prediction_enriched_report.json")
    args = parser.parse_args()
    print(json.dumps(enrich_all(args.input_root, args.output_root, args.report_json), indent=2))


if __name__ == "__main__":
    main()
