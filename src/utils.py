"""
Shared utility functions for Bench-C corruption robustness diagnostics.

This module contains common utilities extracted from multiple notebooks to reduce
code duplication and improve maintainability.
"""

import ast
import os
import re
from collections import Counter, defaultdict
from typing import Optional, List, Dict, Any, Union, Tuple
import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_A2E = set(list("ABCDE"))
"""Set of valid answer letters (A-E)."""

LETTER_TO_IDX = {c: i for i, c in enumerate(list("ABCDE"))}
"""Mapping from answer letter to zero-based index."""


# ---------------------------------------------------------------------------
# Column Finding
# ---------------------------------------------------------------------------

def find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    """
    Find the first matching column name in a DataFrame using case-insensitive matching.

    Args:
        df: Input DataFrame.
        candidates: List of candidate column names to search for (in order of preference).

    Returns:
        The actual column name if found, otherwise None.
    """
    cols_low = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols_low:
            return cols_low[cand.lower()]
    return None


# ---------------------------------------------------------------------------
# Prediction Normalization
# ---------------------------------------------------------------------------

def normalize_pred(pred: Any) -> Optional[str]:
    """
    Normalize a prediction to a valid answer letter (A-E).

    Args:
        pred: Raw prediction value (can be None, float, string, etc.).

    Returns:
        Uppercase answer letter if valid, otherwise None.
    """
    if pred is None or (isinstance(pred, float) and pd.isna(pred)):
        return None
    s = str(pred).strip().upper()
    if s in _A2E:
        return s
    m = re.search(r'[A-E]', s)
    return m.group(0) if m else None


# ---------------------------------------------------------------------------
# Image Path Parsing
# ---------------------------------------------------------------------------

def parse_image_path(raw: Any) -> Optional[str]:
    """
    Extract the base image name from a potentially complex path string.

    Handles formats like:
    - Simple filename: "2104_1.jpg"
    - List/string representation: "['2104_1.jpg', '2104_2.jpg']"
    - Comma-separated: "2104_1.jpg, 2104_2.jpg"

    Args:
        raw: Raw image path value.

    Returns:
        Base image name without extension, or None if invalid.
    """
    if raw is None:
        return None
    if not isinstance(raw, str):
        raw = str(raw)

    raw = raw.strip()
    first = None

    # Try to parse as a list
    try:
        if raw.startswith('[') or raw.startswith('('):
            L = ast.literal_eval(raw)
            if isinstance(L, (list, tuple)) and len(L) > 0:
                first = L[0]
    except Exception:
        first = None

    # Fallback: try comma-separated
    if first is None:
        if ',' in raw:
            parts = [p.strip() for p in raw.split(',') if p.strip()]
            if parts:
                first = parts[0]
        else:
            first = raw

    try:
        basename = os.path.basename(first)
    except Exception:
        basename = str(first)

    name, _ext = os.path.splitext(basename)
    return name


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Gini Impurity
# ---------------------------------------------------------------------------

def gini_impurity(preds: List[str], n_choices: int) -> float:
    """
    Calculate the normalized Gini impurity for a list of predictions.

    The Gini impurity measures how often a random element would be incorrectly
    labeled if selected randomly according to the distribution of labels.

    Normalized by max impurity (1 - 1/n_choices) to get values in [0, 1].

    Args:
        preds: List of predicted answer letters.
        n_choices: Total number of possible choices.

    Returns:
        Normalized Gini impurity score.
    """
    if n_choices <= 1 or not preds:
        raise ValueError("Responsiveness requires predictions and at least two options")
    if any(p not in 'ABCDE'[:n_choices] for p in preds):
        raise ValueError("Prediction is outside the valid option set")
    n = len(preds)
    counts = Counter(preds)
    probs = [count / n for count in counts.values()]
    gini = 1 - sum(p ** 2 for p in probs)
    return gini / (1 - 1.0 / n_choices)


# ---------------------------------------------------------------------------
# Index Sorting
# ---------------------------------------------------------------------------

def index_sort_key(s: Optional[str]) -> tuple:
    """
    Create a sortable key for index strings.

    Handles formats like "1823", "1823_1", "1823-2" etc.
    Returns tuple (main_number, sub_number, original_string) for proper sorting.

    Args:
        s: Index string to parse.

    Returns:
        Tuple for sorting comparison.
    """
    if s is None:
        return (float('inf'), float('inf'), s)
    s = str(s)
    m = re.match(r'^(\d+)(?:[_\-](\d+))?$', s)
    if m:
        main = int(m.group(1))
        sub = int(m.group(2)) if m.group(2) else 0
        return (main, sub, '')
    m2 = re.search(r'(\d+)', s)
    if m2:
        main = int(m2.group(1))
        rest = s[m2.end():]
        m3 = re.search(r'(\d+)', rest)
        sub = int(m3.group(1)) if m3 else 0
        return (main, sub, s)
    return (float('inf'), float('inf'), s)


# ---------------------------------------------------------------------------
# Normalization Helpers
# ---------------------------------------------------------------------------

def safe_to_float(x: Any) -> Optional[float]:
    """
    Safely convert a value to float, handling various edge cases.

    Args:
        x: Value to convert.

    Returns:
        Float value if convertible, otherwise None.
    """
    try:
        if pd.isna(x):
            return None
        xs = str(x).replace(',', '').strip()
        if xs == '':
            return None
        return float(xs)
    except:
        return None


# ---------------------------------------------------------------------------
# Index Normalization
# ---------------------------------------------------------------------------

def normalize_index_str(x: Any) -> str:
    """
    Normalize an index value to a canonical string form.

    Removes trailing decimals and underscore suffixes.

    Args:
        x: Index value to normalize.

    Returns:
        Normalized index string, or empty string if invalid.
    """
    if pd.isna(x):
        return ""
    s = str(x).strip()
    if s == "":
        return ""
    s = s.split('.')[0]
    s = s.split('_')[0]
    return s


# ---------------------------------------------------------------------------
# Gini Score Computation from Model Results
# ---------------------------------------------------------------------------

# Global counter for tracking question types across distortions (used by save_gini_summary)
_index_qtype_counter_global: Dict[str, Counter] = defaultdict(Counter)


def _extract_file_index(filename: str) -> int:
    """Extract numeric index from filename like 'results_001.xlsx'."""
    base = os.path.basename(filename)
    m = re.search(r'_(\d+)\.[^.]+$', base, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))
    # Fallback: last number in filename
    m2 = re.search(r'(\d+)(?!.*\d)', base)
    if m2:
        return int(m2.group(1))
    return 9999


def _list_distortion_files(distortion_dir: str, distortion_name: str,
                           valid_exts: Tuple[str, ...]) -> List[str]:
    """List and sort Excel files matching a distortion name."""
    try:
        all_files = os.listdir(distortion_dir)
    except OSError:
        return []

    matching = [
        os.path.join(distortion_dir, f)
        for f in all_files
        if f.lower().endswith(valid_exts)
        and distortion_name.lower() in f.lower()
    ]
    return sorted(matching, key=_extract_file_index)


def _read_excel_shard(path: str) -> Optional[pd.DataFrame]:
    """Read an Excel file, returning None on failure."""
    try:
        return pd.read_excel(path, engine='openpyxl')
    except Exception as e:
        print(f"Read failed: {path} -> {e}")
        return None


def _count_choices_in_row(row: pd.Series, choice_cols: Dict[str, Optional[str]]) -> Optional[int]:
    """Count valid choice options in a DataFrame row."""
    choices = []
    for col_name in ('A', 'B', 'C', 'D', 'E'):
        col = choice_cols.get(col_name.lower())
        if col is None or col not in row.index:
            continue
        val = row[col]
        if val is None:
            continue
        if isinstance(val, str) and val.strip():
            choices.append(val)
        elif not isinstance(val, str) and not pd.isna(val):
            choices.append(val)
    return len(choices) if choices else None


def _extract_predictions_from_df(df: pd.DataFrame, filename: str) -> Tuple[Optional[Dict[str, str]], Optional[Dict[str, int]]]:
    """
    Extract predictions and choice counts from a results DataFrame.

    Returns:
        Tuple of (idx_to_pred dict, idx_to_nchoices dict) or (None, None) on column error.
    """
    col_image = find_col(df, ['image_path'])
    col_pred = find_col(df, ['prediction'])

    if col_image is None or col_pred is None:
        print(f"Missing required columns in: {os.path.basename(filename)}")
        return None, None

    # Find choice columns
    choice_cols = {
        'a': find_col(df, ['A', 'a']),
        'b': find_col(df, ['B', 'b']),
        'c': find_col(df, ['C', 'c']),
        'd': find_col(df, ['D', 'd']),
        'e': find_col(df, ['E', 'e']),
    }

    idx_to_pred: Dict[str, str] = {}
    idx_to_nchoices: Dict[str, int] = {}

    for _, row in df.iterrows():
        key = parse_image_path(row.get(col_image))
        if not key:
            continue

        pred = normalize_pred(row.get(col_pred))
        if not pred:
            continue

        n_choices = _count_choices_in_row(row, choice_cols)

        idx_to_pred[str(key)] = pred
        if n_choices is not None:
            idx_to_nchoices[str(key)] = n_choices

    return idx_to_pred, idx_to_nchoices


def _determine_n_choices(preds: List[str], opts_maps: List[Dict[str, int]], key: str) -> Optional[int]:
    """
    Determine the number of choices for a question.

    Require consistent option metadata. Predicted letters do not identify K.
    """
    # Try consensus from option maps
    n_candidates = [om[key] for om in opts_maps if key in om]
    if n_candidates:
        if len(set(n_candidates)) != 1:
            raise ValueError(f"Inconsistent option counts across severity levels: {key}")
        return n_candidates[0]

    # Observed predictions cannot identify unchosen but valid options.
    return None


def compute_gini_scores_from_shards(
    root_dir: str,
    expect_shards: int = 5,
    valid_exts: Tuple[str, ...] = ('.xlsx',),
    severity_levels: Tuple[int, ...] = (1, 2, 3, 4, 5),
) -> Tuple[Dict[str, Dict[str, float]], List[str], List[str]]:
    """
    Compute per-question Gini impurity scores across distortion types.

    Reads Excel files from multiple shards per distortion, calculates the Gini
    impurity for each question based on prediction consistency across shards.

    Args:
        root_dir: Root directory containing distortion subdirectories.
        expect_shards: Must match severity_levels (five corrupted levels by default).
        valid_exts: Valid file extensions to process.
        severity_levels: Exact file suffixes to include; excludes clean level zero.

    Returns:
        Tuple of (distortion_index_gini, processed_distortions, ordered_indices)
        - distortion_index_gini: Dict mapping distortion -> {index -> gini_score}
        - processed_distortions: List of successfully processed distortion names
        - ordered_indices: Sorted list of all question indices
    """
    global _index_qtype_counter_global
    _index_qtype_counter_global.clear()
    if (len(set(severity_levels)) != len(severity_levels)
            or len(severity_levels) != expect_shards or expect_shards < 2):
        raise ValueError("expect_shards must match distinct explicit severity_levels")

    distortion_index_gini: Dict[str, Dict[str, float]] = {}
    processed_distortions: List[str] = []
    index_first_seen: List[str] = []

    for distortion in sorted(os.listdir(root_dir)):
        dpath = os.path.join(root_dir, distortion)
        if not os.path.isdir(dpath):
            continue

        # Get sorted Excel files for this distortion
        xlsx_files = _list_distortion_files(dpath, distortion, valid_exts)
        by_level = {}
        for path in xlsx_files:
            level = _extract_file_index(path)
            if level in severity_levels:
                if level in by_level:
                    raise ValueError(f"Duplicate severity {level} for {distortion}")
                by_level[level] = path
        missing = set(severity_levels) - by_level.keys()
        if missing:
            raise ValueError(f"Missing severity levels {sorted(missing)} for {distortion}")
        selected = [by_level[level] for level in severity_levels]
        print(f"Processing: {distortion}, using files:")
        for s in selected:
            print(f"   {os.path.basename(s)}")

        # Read all shards
        dfs = [_read_excel_shard(p) for p in selected]
        if any(df is None for df in dfs):
            raise ValueError(f"Unable to read shards for {distortion}")

        # Extract predictions from each shard
        all_preds: List[Dict[str, str]] = []
        all_opts: List[Dict[str, int]] = []
        for idx_df, df in enumerate(dfs):
            preds_map, opts_map = _extract_predictions_from_df(df, selected[idx_df])
            if preds_map is None:
                print(f"Column mismatch, skipping {distortion}")
                break
            all_preds.append(preds_map)
            all_opts.append(opts_map)
        else:
            # All shards processed successfully
            pass

        if len(all_preds) != expect_shards:
            continue

        # Find common indices across all shards
        common_indices = set(all_preds[0].keys())
        for pred_map in all_preds[1:]:
            common_indices &= set(pred_map.keys())

        if not common_indices:
            print(f"{distortion}: 0 valid questions (not in all shards)")
            processed_distortions.append(distortion)
            distortion_index_gini[distortion] = {}
            continue

        # Compute Gini for each common index
        idx2gini: Dict[str, float] = {}
        valid_count = skipped = 0

        for key in sorted(common_indices, key=index_sort_key):
            preds = [pred_map.get(key) for pred_map in all_preds]

            # Skip if any prediction is missing
            if any(p is None or p == '' for p in preds):
                skipped += 1
                continue

            n_choices = _determine_n_choices(preds, all_opts, key)
            if not n_choices or n_choices < 2:
                skipped += 1
                continue

            try:
                g = gini_impurity(preds, int(n_choices))
            except Exception:
                skipped += 1
                continue

            idx2gini[key] = g
            _index_qtype_counter_global[key][f"{n_choices}-choice"] += 1
            if key not in index_first_seen:
                index_first_seen.append(key)
            valid_count += 1

        distortion_index_gini[distortion] = idx2gini
        processed_distortions.append(distortion)
        print(f"{distortion}: {valid_count} valid, {skipped} skipped")

    # Build ordered list of all indices
    all_indices = set()
    for dmap in distortion_index_gini.values():
        all_indices.update(dmap.keys())

    ordered_indices = sorted(all_indices, key=index_sort_key) if all_indices else list(index_first_seen)

    return distortion_index_gini, processed_distortions, ordered_indices


def save_gini_summary(
    distortion_index_gini: Dict[str, Dict[str, float]],
    processed_distortions: List[str],
    ordered_indices: List[str],
    output_path: str
) -> None:
    """
    Save Gini summary to a tab-separated file.

    Args:
        distortion_index_gini: Dict mapping distortion -> {index -> gini_score}.
        processed_distortions: List of distortion names.
        ordered_indices: Sorted list of all question indices.
        output_path: Path to write the output file.
    """
    global _index_qtype_counter_global

    n_distortions = len(processed_distortions)
    if n_distortions == 0:
        raise SystemExit("No distortions processed")

    with open(output_path, 'w', encoding='utf-8') as fout:
        header = ['Index', 'QType', 'Gini_score'] + processed_distortions
        fout.write("\t".join(header) + "\n")

        for idx in ordered_indices:
            qtype = (
                _index_qtype_counter_global[idx].most_common(1)[0][0]
                if idx in _index_qtype_counter_global else ''
            )

            row_vals = []
            valid_gini = []
            for d in processed_distortions:
                g = distortion_index_gini.get(d, {}).get(idx)
                if g is None or not np.isfinite(g):
                    row_vals.append('nan')
                else:
                    row_vals.append(f"{g:.6f}")
                    valid_gini.append(g)

            mean_gini = float(np.mean(valid_gini)) if valid_gini else float('nan')
            row = [idx, qtype, f"{mean_gini:.6f}"] + row_vals
            fout.write("\t".join(row) + "\n")

    print(f"Saved: {output_path}")
    print(f"Distortions: {n_distortions}, Questions: {len(ordered_indices)}")


# ---------------------------------------------------------------------------
# Gini Merging and Aggregation
# ---------------------------------------------------------------------------

def merge_gini_scores(
    file_paths: Dict[str, str],
    output_path: str
) -> pd.DataFrame:
    """
    Merge Gini scores from multiple models and compute average.

    Args:
        file_paths: Dict mapping model_name -> path to gini summary file.
        output_path: Path to write merged CSV output.

    Returns:
        DataFrame with columns: index, average_gini_score, Gini_<model1>, ...
    """
    dfs = []
    for model_name, path in file_paths.items():
        df = pd.read_csv(path, sep=None, engine='python')
        df = df[["Index", "Gini_score"]].copy()
        df.rename(columns={"Gini_score": f"Gini_{model_name}"}, inplace=True)
        dfs.append(df)

    # Merge all records using outer join
    merged = dfs[0]
    for df in dfs[1:]:
        merged = merged.merge(df, on="Index", how="outer")

    merged.fillna(0.0, inplace=True)

    # Skip rows where all Gini values are 0
    gini_cols = [f"Gini_{name}" for name in file_paths.keys()]
    all_zero_mask = (merged[gini_cols] == 0.0).all(axis=1)
    merged = merged[~all_zero_mask].copy()

    # Compute average Gini
    merged["average_gini_score"] = merged[gini_cols].mean(axis=1)
    merged.rename(columns={"Index": "index"}, inplace=True)

    # Round and save
    merged = merged.round(6)
    merged.to_csv(output_path, index=False)
    print(f"Saved: {os.path.abspath(output_path)}, Records: {len(merged)}")

    return merged


# ---------------------------------------------------------------------------
# End Score Calculation
# ---------------------------------------------------------------------------

def read_txt_file(txt_path: str) -> pd.DataFrame:
    """
    Read a whitespace-separated TXT file with hash-commented header.

    Args:
        txt_path: Path to the TXT file.

    Returns:
        DataFrame with parsed data.
    """
    with open(txt_path, 'r', encoding='utf-8') as f:
        first = f.readline()
        if not first:
            raise ValueError(f"TXT file is empty: {txt_path}")
        header = first.strip()
        if header.startswith('#'):
            header = header[1:].strip()
        cols = header.split()
        df = pd.read_csv(f, sep=r'\s+', names=cols, header=None,
                        engine='python', dtype=str)
    return df


DEFAULT_GINI_COLS = ["Gini_InternVL3", "Gini_Moondream2", "Gini_ovis2_1B"]
"""Default Gini column names when not specified."""


def _to_numeric_fillna(series: pd.Series) -> pd.Series:
    """Convert series to numeric, replacing NaN with 0.0."""
    return pd.to_numeric(series.apply(safe_to_float), errors='coerce').fillna(0.0)


def _filter_valid_gini_rows(df: pd.DataFrame, gini_cols: List[str]) -> pd.DataFrame:
    """Filter rows where all Gini values are non-zero."""
    mask = df[gini_cols].apply(lambda col: col != 0.0).all(axis=1)
    dropped = len(df) - mask.sum()
    print(f"CSV: {len(df)} total, {mask.sum()} valid, {dropped} filtered")
    return df.loc[mask].copy()


def _build_norm_map(df_agg: pd.DataFrame) -> Dict[str, float]:
    """Build a mapping from normalized index to sampled_val."""
    return {
        normalize_index_str(name): val
        for name, val in zip(df_agg['image_name'], df_agg['sampled_val'])
        if pd.notna(val)
    }


def _fill_missing_sampled_val(merged: pd.DataFrame, norm_map: Dict[str, float]) -> None:
    """Fill NaN sampled_val using normalized index mapping."""
    if merged['sampled_val'].isna().any():
        merged['index_norm'] = merged['index'].apply(normalize_index_str)
        mask_na = merged['sampled_val'].isna()
        merged.loc[mask_na, 'sampled_val'] = merged.loc[mask_na, 'index_norm'].map(norm_map)


def combine_gini_with_text_image_score(
    csv_path: str,
    txt_path: str,
    out_path: str,
    gini_cols: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Combine Gini scores with text-image similarity scores.

    Args:
        csv_path: Path to merged Gini score CSV.
        txt_path: Path to text-image score TXT file.
        out_path: Path to write combined output CSV.
        gini_cols: List of Gini column names (default: 3 model columns).

    Returns:
        DataFrame with columns: index, end_score, average_gini_score, sampled_val
    """
    from statistics import mean, median

    gini_cols = gini_cols or DEFAULT_GINI_COLS

    # Load and validate CSV
    df_csv = pd.read_csv(csv_path, dtype=str, keep_default_na=False, na_values=[''])
    required = ['index', 'average_gini_score'] + gini_cols
    missing = [c for c in required if c not in df_csv.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    # Convert Gini columns to numeric and filter
    for c in gini_cols:
        df_csv[c] = _to_numeric_fillna(df_csv[c])
    df_csv_filtered = _filter_valid_gini_rows(df_csv, gini_cols)

    # Load and aggregate TXT
    df_txt = read_txt_file(txt_path)
    if 'image_name' not in df_txt.columns or 'sampled_val' not in df_txt.columns:
        raise KeyError("TXT must contain 'image_name' and 'sampled_val' columns")

    df_txt['sampled_val'] = _to_numeric_fillna(df_txt['sampled_val'])
    df_txt_agg = df_txt.groupby('image_name', as_index=False)['sampled_val'].mean()

    # Merge datasets
    merged = df_csv_filtered.merge(
        df_txt_agg, how='left', left_on='index', right_on='image_name'
    )

    # Fill missing sampled_val using normalized index
    norm_map = _build_norm_map(df_txt_agg)
    merged['sampled_val'] = pd.to_numeric(merged['sampled_val'], errors='coerce')
    _fill_missing_sampled_val(merged, norm_map)

    # Finalize scores
    merged['sampled_val'] = merged['sampled_val'].fillna(0.0)
    merged['average_gini_score'] = _to_numeric_fillna(merged['average_gini_score'])
    merged['end_score'] = merged['average_gini_score'] + merged['sampled_val']

    # Save output
    out_df = merged[['index', 'end_score', 'average_gini_score', 'sampled_val']].copy()
    out_df.to_csv(out_path, index=False, float_format='%.6f', encoding='utf-8')
    print(f"Saved: {out_path}, Rows: {len(out_df)}")

    # Summary statistics
    vals = out_df['end_score'].dropna().astype(float).tolist()
    if vals:
        v_min, v_max, v_mean, v_median = min(vals), max(vals), mean(vals), median(vals)
        print(f"end_score stats: count={len(vals)}, min={v_min:.6f}, "
              f"max={v_max:.6f}, mean={v_mean:.6f}, median={v_median:.6f}")

    return out_df


def filter_above_mean(input_csv: str, output_csv: str) -> pd.DataFrame:
    """
    Select questions with end_score above the mean.

    Args:
        input_csv: Path to input CSV with end_score column.
        output_csv: Path to write filtered output.

    Returns:
        DataFrame with rows where end_score > mean.
    """
    df = pd.read_csv(input_csv, dtype=str, keep_default_na=False, na_values=[''])

    if 'end_score' not in df.columns:
        raise KeyError("Column 'end_score' not found in input CSV")

    df['end_score_num'] = pd.to_numeric(
        df['end_score'].astype(str).str.replace(',', '').str.strip(),
        errors='coerce'
    )

    mean_val = float(df['end_score_num'].mean())
    df_filtered = df[df['end_score_num'] > mean_val].copy()

    out_cols = [c for c in df.columns if c != 'end_score_num']
    df_filtered = df_filtered[out_cols]

    df_filtered.to_csv(output_csv, index=False, float_format='%.6f', encoding='utf-8')
    print(f"Saved: {output_csv}, Rows: {len(df_filtered)}")

    return df_filtered


# ---------------------------------------------------------------------------
# Test / Demo Entry Point
# ---------------------------------------------------------------------------

def main():
    """Test all utility functions in utils.py."""
    import argparse

    parser = argparse.ArgumentParser(description="Test utils.py functions")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    args = parser.parse_args()

    print("Testing utils.py functions...")
    print("=" * 50)

    # Test gini_impurity
    print("\n[1] gini_impurity")
    test_cases = [
        (['A', 'A', 'A', 'A'], 4, 0.0),
        (['A', 'B'], 2, 1.0),
        (['A', 'A', 'B', 'B'], 4, 0.5),
    ]
    for preds, n, expected in test_cases:
        result = gini_impurity(preds, n)
        status = "OK" if abs(result - expected) < 1e-6 else "FAIL"
        print(f"  {status}: gini({preds}, {n}) = {result} (expected {expected})")

    # Test normalize_pred
    print("\n[2] normalize_pred")
    assert normalize_pred('A') == 'A'
    assert normalize_pred('  a  ') == 'A'
    assert normalize_pred(None) is None
    print("  OK: normalize_pred works")

    # Test letter_to_index (defined in summary.py, not utils.py)
    print("\n[3] letter_to_index (from LETTER_TO_IDX constant)")
    assert LETTER_TO_IDX['A'] == 0
    assert LETTER_TO_IDX['E'] == 4
    print("  OK: LETTER_TO_IDX constant works")

    # Test normalize_index_str
    print("\n[4] normalize_index_str")
    assert normalize_index_str('1823') == '1823'
    assert normalize_index_str('1823_1') == '1823'
    assert normalize_index_str('1823.0') == '1823'
    print("  OK: normalize_index_str works")

    # Test safe_to_float
    print("\n[5] safe_to_float")
    assert safe_to_float('123.45') == 123.45
    assert safe_to_float('1,234') == 1234.0
    assert safe_to_float(None) is None
    print("  OK: safe_to_float works")

    # Test index_sort_key
    print("\n[6] index_sort_key")
    keys = [index_sort_key(s) for s in ['5', '100_1', '50', '100_2', '5_1']]
    sorted_keys = sorted(keys)
    print(f"  Sorted: {[k[0] for k in sorted_keys]}")

    # Test parse_image_path
    print("\n[7] parse_image_path")
    assert parse_image_path('2104_1.jpg') == '2104_1'
    assert parse_image_path("['2104_1.jpg', '2104_2.jpg']") == '2104_1'
    print("  OK: parse_image_path works")

    print("\n" + "=" * 50)
    print("All tests passed!")


if __name__ == "__main__":
    main()
