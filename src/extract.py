"""
Extract discriminative questions from the full dataset based on selected indices.

This module extracts questions from end_bench TSV files using indices
specified in a JSON file.
"""

import json
import os
from typing import List, Set, Optional

import pandas as pd

from utils import normalize_index_str


# ---------------------------------------------------------------------------
# Core Extraction Functions
# ---------------------------------------------------------------------------

def load_indices_from_json(json_path: str) -> Set[str]:
    """
    Load question indices from a JSON file.

    Args:
        json_path: Path to JSON file containing indices.

    Returns:
        Set of normalized index strings.
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    items = data if not isinstance(data, dict) else [data]
    base_indices = set()

    for it in items:
        if isinstance(it, dict) and 'index' in it:
            raw = it['index']
        else:
            raw = it

        nid = normalize_index_str(raw)
        if nid != "":
            base_indices.add(nid)

    return base_indices


def find_matching_tsv_files(
    folder: str,
    distortion: str,
    level: int
) -> List[str]:
    """
    Find TSV files matching a distortion type and severity level.

    Case-insensitive matching for robustness.

    Args:
        folder: Directory to search.
        distortion: Distortion type name.
        level: Severity level (1-5).

    Returns:
        List of matching file paths.
    """
    want_mid_lower = distortion.lower()
    suffix = f"_{level}.tsv"
    prefix = "end_bench_"

    res = []
    for fname in os.listdir(folder):
        lf = fname.lower()
        if not lf.startswith(prefix) or not lf.endswith(suffix.lower()):
            continue
        mid = fname[len(prefix):-len(suffix)]
        if mid.lower() == want_mid_lower:
            res.append(os.path.join(folder, fname))

    return res


def extract_questions_from_tsv(
    tsv_path: str,
    indices: Set[str]
) -> pd.DataFrame:
    """
    Extract rows from a TSV file matching the given indices.

    Args:
        tsv_path: Path to TSV file.
        indices: Set of index strings to match.

    Returns:
        DataFrame with matching rows.
    """
    df = pd.read_csv(tsv_path, sep="\t", dtype=str)

    norm = df['index'].fillna('').apply(normalize_index_str)
    mask = norm.isin(indices)

    return df[mask].copy()


def extract_discriminative_questions(
    tsv_folder: str,
    json_path: str,
    output_dir: str,
    distortions: Optional[List[str]] = None,
    levels: Optional[List[int]] = None,
    output_columns: Optional[List[str]] = None
) -> None:
    """
    Extract discriminative questions from TSV files based on indices in JSON.

    Args:
        tsv_folder: Directory containing end_bench_*.tsv files.
        json_path: Path to JSON file with selected indices.
        output_dir: Directory to write bench_c_*.tsv files.
        distortions: List of distortion types to process.
        levels: List of severity levels to process.
        output_columns: Column order for output files.
    """
    if distortions is None:
        distortions = [
            "brightness", "contrast", "defocus_blur", "elastic_transform",
            "fog", "frost", "gaussian_blur", "gaussian_noise", "glass_blur",
            "impulse_noise", "jpeg_compression", "motion_blur", "pixelate",
            "saturate", "shot_noise", "snow", "spatter", "speckle_noise", "zoom_blur"
        ]

    if levels is None:
        levels = [1, 2, 3, 4, 5]

    if output_columns is None:
        output_columns = [
            "index", "question", "hint", "A", "B", "C", "D", "E",
            "answer", "category", "image", "l2-category", "image_path"
        ]

    os.makedirs(output_dir, exist_ok=True)

    base_indices = load_indices_from_json(json_path)
    print(f"Loaded {len(base_indices)} indices from JSON")

    for d in distortions:
        for lvl in levels:
            matched_files = find_matching_tsv_files(tsv_folder, d, lvl)

            if not matched_files:
                print(f"File not found: end_bench_{d}_{lvl}.tsv")
                continue

            collected = []
            total_matched = 0

            for fp in matched_files:
                try:
                    df = extract_questions_from_tsv(fp, base_indices)
                    if not df.empty:
                        collected.append(df)
                        total_matched += len(df)
                except Exception as e:
                    print(f"Error reading: {fp}, error: {e}")
                    continue

            if collected:
                out_df = pd.concat(collected, ignore_index=True)

                # Ensure all output columns exist
                for c in output_columns:
                    if c not in out_df.columns:
                        out_df[c] = ""

                other_cols = [c for c in out_df.columns if c not in output_columns]
                final_cols = output_columns + other_cols
                out_df = out_df[final_cols]

                out_name = f"bench_c_{d}_{lvl}.tsv"
                out_path = os.path.join(output_dir, out_name)
                out_df.to_csv(out_path, sep="\t", index=False)
                print(f"Saved: {out_name} ({total_matched} entries)")
            else:
                print(f"No matching indices: distortion={d}, level={lvl}")

    print("Extraction complete")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main():
    """Command-line interface for extract module."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Extract discriminative questions from TSV files"
    )
    parser.add_argument(
        "--tsv_folder",
        type=str,
        required=True,
        help="Directory containing end_bench_*.tsv files"
    )
    parser.add_argument(
        "--json",
        type=str,
        required=True,
        help="Path to JSON file with selected indices"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output directory"
    )
    parser.add_argument(
        "--distortions",
        nargs="+",
        default=None,
        help="Distortion types to process (default: all)"
    )
    parser.add_argument(
        "--levels",
        nargs="+",
        type=int,
        default=[1, 2, 3, 4, 5],
        help="Severity levels (default: 1 2 3 4 5)"
    )

    args = parser.parse_args()

    extract_discriminative_questions(
        tsv_folder=args.tsv_folder,
        json_path=args.json,
        output_dir=args.output,
        distortions=args.distortions,
        levels=args.levels,
    )


if __name__ == "__main__":
    main()
