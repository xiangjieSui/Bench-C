"""
Prepare evaluation TSVs for fixed Bench-C corrupted images.

This helper rewrites only the ``image_path`` column of the official Bench-C TSV
so that ``src.evaluate`` can read images from
``data/bench_c_corrupted/<distortion>/<severity>/``. It preserves questions,
answers, categories, and all other fields.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

try:
    from .corruption.pipeline import ALL_DISTORTIONS
except ImportError:  # pragma: no cover
    from corruption.pipeline import ALL_DISTORTIONS


DEFAULT_LEVELS = [1, 2, 3, 4, 5]


def _raise_csv_field_limit() -> None:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit = int(limit / 10)


def _index_from_row(row: Dict[str, str]) -> str:
    return str(row.get("index", "")).strip()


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


def _image_filename(row: Dict[str, str], extension: str) -> str:
    original_path = _parse_image_path(row.get("image_path", ""))
    if original_path:
        basename = os.path.basename(original_path)
        if basename:
            return basename
    idx = _index_from_row(row)
    if not idx:
        raise ValueError("row is missing index and image_path")
    return f"{idx}.{extension.lstrip('.')}"


def _read_tsv(path: str) -> tuple[List[str], List[Dict[str, str]]]:
    _raise_csv_field_limit()
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        return list(reader.fieldnames or []), list(reader)


def _write_tsv(path: str, fieldnames: Sequence[str], rows: Sequence[Dict[str, str]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def prepare_one_tsv(
    bench_tsv: str,
    output_tsv: str,
    image_extension: str = "jpg",
    require_images: bool = False,
) -> Dict[str, object]:
    """Write one corrupted-evaluation TSV next to its corrupted images."""
    fieldnames, rows = _read_tsv(bench_tsv)
    if "image_path" not in fieldnames:
        raise ValueError(f"{bench_tsv} must contain image_path")
    if "index" not in fieldnames:
        raise ValueError(f"{bench_tsv} must contain index")

    output_dir = Path(output_tsv).parent
    rewritten: List[Dict[str, str]] = []
    missing_images: List[str] = []
    for row in rows:
        item = dict(row)
        filename = _image_filename(item, image_extension)
        item["image_path"] = f"/{filename}"
        if require_images and not (output_dir / filename).exists():
            missing_images.append(filename)
        rewritten.append(item)
    _write_tsv(output_tsv, fieldnames, rewritten)
    return {
        "output_tsv": output_tsv,
        "rows": len(rewritten),
        "missing_images": missing_images[:20],
        "missing_image_count": len(missing_images),
        "status": "ready" if not missing_images else "partial",
    }


def prepare_tree(
    bench_tsv: str = "data/bench_c/bench_c.tsv",
    corrupted_root: str = "data/bench_c_corrupted",
    distortions: Optional[Sequence[str]] = None,
    levels: Optional[Sequence[int]] = None,
    image_extension: str = "jpg",
    require_images: bool = False,
) -> Dict[str, object]:
    """Write one TSV per official distortion/severity directory."""
    selected_distortions = list(distortions or ALL_DISTORTIONS)
    selected_levels = list(levels or DEFAULT_LEVELS)
    outputs = []
    for distortion in selected_distortions:
        for level in selected_levels:
            output_tsv = os.path.join(corrupted_root, distortion, str(level), "bench_c.tsv")
            outputs.append(prepare_one_tsv(bench_tsv, output_tsv, image_extension, require_images))
    ready = sum(1 for item in outputs if item["status"] == "ready")
    partial = sum(1 for item in outputs if item["status"] == "partial")
    return {
        "outputs": outputs,
        "summary": {
            "files": len(outputs),
            "ready": ready,
            "partial": partial,
            "rows_per_file": outputs[0]["rows"] if outputs else 0,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare fixed-scope corrupted Bench-C evaluation TSVs")
    parser.add_argument("--bench-tsv", default="data/bench_c/bench_c.tsv")
    parser.add_argument("--corrupted-root", default="data/bench_c_corrupted")
    parser.add_argument("--distortions", nargs="+")
    parser.add_argument("--levels", nargs="+", type=int)
    parser.add_argument("--image-extension", default="jpg")
    parser.add_argument("--require-images", action="store_true")
    parser.add_argument("--report-json", default="results/corrupted_tsv_report.json")
    args = parser.parse_args()

    result = prepare_tree(
        bench_tsv=args.bench_tsv,
        corrupted_root=args.corrupted_root,
        distortions=args.distortions,
        levels=args.levels,
        image_extension=args.image_extension,
        require_images=args.require_images,
    )
    os.makedirs(os.path.dirname(args.report_json), exist_ok=True)
    with open(args.report_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"report_json": args.report_json, **result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
