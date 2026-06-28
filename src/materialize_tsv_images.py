"""
Materialize embedded TSV images to files.

Bench-C TSV files may store JPEG/PNG bytes as base64 in the ``image`` column
while ``image_path`` records the intended filename. This helper writes those
embedded images to disk so the fixed corruption pipeline can operate on normal
image files. It does not alter questions, answers, or corruption definitions.
"""

import argparse
import base64
import binascii
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


IMAGE_SIGNATURES = {
    b"\xff\xd8\xff": ".jpg",
    b"\x89PNG\r\n\x1a\n": ".png",
    b"GIF87a": ".gif",
    b"GIF89a": ".gif",
    b"BM": ".bmp",
}


def _raise_csv_field_limit() -> None:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit = int(limit / 10)


def _read_rows(tsv_path: str) -> Tuple[List[str], List[Dict[str, str]]]:
    _raise_csv_field_limit()
    with open(tsv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        return list(reader.fieldnames or []), list(reader)


def _parse_image_path(raw: str) -> str:
    value = str(raw or "").strip()
    if value.startswith("["):
        try:
            parsed = json.loads(value.replace("'", '"'))
            if parsed:
                value = str(parsed[0])
        except (json.JSONDecodeError, ValueError, TypeError):
            value = value.strip("[]'\"")
    return value.strip().strip("'\"")


def _safe_filename(row: Dict[str, str], extension: str) -> str:
    path_value = _parse_image_path(row.get("image_path", ""))
    if path_value:
        name = os.path.basename(path_value)
    else:
        name = str(row.get("index", "")).strip()
    if not name:
        raise ValueError("row has neither image_path nor index")
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    stem, ext = os.path.splitext(name)
    if ext:
        return name
    return f"{stem}{extension}"


def _decode_image(value: str) -> bytes:
    payload = str(value or "").strip()
    if payload.startswith("data:image"):
        payload = payload.split(",", 1)[-1]
    try:
        return base64.b64decode(payload, validate=True)
    except binascii.Error:
        return base64.b64decode(payload)


def _detect_extension(blob: bytes, fallback: str = ".jpg") -> str:
    for signature, ext in IMAGE_SIGNATURES.items():
        if blob.startswith(signature):
            return ext
    return fallback if fallback.startswith(".") else f".{fallback}"


def materialize_images(
    tsv_path: str,
    output_dir: str,
    image_column: str = "image",
    overwrite: bool = False,
    max_rows: Optional[int] = None,
) -> Dict[str, object]:
    """Write embedded TSV images to ``output_dir``."""
    fieldnames, rows = _read_rows(tsv_path)
    if image_column not in fieldnames:
        raise ValueError(f"{tsv_path} must contain {image_column}")

    os.makedirs(output_dir, exist_ok=True)
    written = 0
    skipped = 0
    failed: List[Dict[str, str]] = []
    outputs: List[str] = []

    for row in rows[:max_rows]:
        idx = str(row.get("index", "")).strip()
        try:
            blob = _decode_image(row.get(image_column, ""))
            ext = _detect_extension(blob)
            filename = _safe_filename(row, ext)
            out_path = os.path.join(output_dir, filename)
            if os.path.exists(out_path) and not overwrite:
                skipped += 1
                outputs.append(out_path)
                continue
            with open(out_path, "wb") as f:
                f.write(blob)
            written += 1
            outputs.append(out_path)
        except Exception as exc:
            failed.append({"index": idx, "error": str(exc)})

    status = "ready" if not failed else "partial"
    return {
        "status": status,
        "tsv_path": tsv_path,
        "output_dir": output_dir,
        "rows": min(len(rows), max_rows) if max_rows is not None else len(rows),
        "written": written,
        "skipped_existing": skipped,
        "failed_count": len(failed),
        "failed_examples": failed[:20],
        "output_examples": outputs[:20],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Materialize base64 TSV images to files")
    parser.add_argument("--tsv", default="data/bench_c/bench_c.tsv")
    parser.add_argument("--output-dir", default="data/bench_c/bench_c_pictures/discriminative_bench")
    parser.add_argument("--image-column", default="image")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--report-json", default="results/materialized_images_report.json")
    args = parser.parse_args()

    result = materialize_images(
        tsv_path=args.tsv,
        output_dir=args.output_dir,
        image_column=args.image_column,
        overwrite=args.overwrite,
        max_rows=args.max_rows,
    )
    os.makedirs(os.path.dirname(args.report_json), exist_ok=True)
    with open(args.report_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"report_json": args.report_json, **{k: result[k] for k in ["status", "rows", "written", "skipped_existing", "failed_count"]}}, indent=2))


if __name__ == "__main__":
    main()
