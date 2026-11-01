"""
Robustness Metrics Summary - Aggregate and summarize robustness evaluation results.

This module provides functions to process model prediction results and generate
summary statistics for corruption robustness evaluation.

Pipeline:
    1. Load clean (severity=0) and corrupted (severity=1-5) prediction CSVs
    2. Merge clean/corrupted on sample Index
    3. Compute per-sample metrics (dAcc, dS, dC, RAS, etc.)
    4. Aggregate to dataset-level metrics (arithmetic means by default)
    5. Save per-sample CSVs and summary CSV

Example:
    from src.summary import process_robustness_results

    process_robustness_results(
        root_dir="results/model_predictions/Qwen2.5-VL",
        out_dir="results/robustness/Qwen2.5-VL",
        gini_json_path="results/selection/average_gini_score.json"
    )
"""

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass

import numpy as np
import pandas as pd

try:
    from .metrics import compute_metric_suite, compute_metrics, entropy, ece_single, normalize_probs, logits_to_probs, metric_mean
    from .utils import LETTER_TO_IDX, find_col
except ImportError:  # Support direct script execution.
    from metrics import compute_metric_suite, compute_metrics, entropy, ece_single, normalize_probs, logits_to_probs, metric_mean
    from utils import LETTER_TO_IDX, find_col



# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------

@dataclass
class RobustnessResult:
    """Container for robustness evaluation results."""
    distortion: str
    severity: int
    num_samples: int
    accuracy_orig: float
    accuracy_deg: float
    dAccuracy: float
    mean_dS: float
    mean_dC: float
    mean_RAS: float
    mean_top1_consistency: float
    mean_dConfidence: float
    mean_dBrier: float
    mean_dNLL: float
    mean_JS: float
    absolute_robustness: float
    relative_robustness: float
    ECE0: float
    ECEd: float
    dECE: float
    mean_S_O: float
    mean_C_O: float
    mean_C_O_deg: float


# ---------------------------------------------------------------------------
# CSV Parsing Utilities
# ---------------------------------------------------------------------------

def _file_preview(path: str, n_chars: int = 2000, n_lines: int = 5) -> Dict:
    """Get file size and first few lines for debugging."""
    try:
        with open(path, 'rb') as f:
            b = f.read(n_chars)
        try:
            s = b.decode('utf-8', errors='replace')
        except Exception:
            s = str(b)
        head_lines = s.splitlines()[:n_lines]
        return {"size_bytes": os.path.getsize(path), "preview_head": "\n".join(head_lines)}
    except Exception as e:
        return {"error": str(e)}


def read_csv_safe(path: str) -> pd.DataFrame:
    """
    Read CSV with multiple fallback strategies.

    Args:
        path: Path to CSV file.

    Returns:
        DataFrame with string dtype to preserve all values.

    Raises:
        RuntimeError: If all parsing attempts fail.
    """
    path = str(path)
    last_exc = None

    # Try standard pandas read
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""], low_memory=False)
        return df
    except Exception as e:
        last_exc = e

    # Try Python engine with custom separators
    try:
        df = pd.read_csv(
            path,
            dtype=str,
            keep_default_na=False,
            na_values=[""],
            engine='python',
            sep=',',
            quotechar='"',
            on_bad_lines='warn',
            encoding='utf-8',
            errors='replace'
        )
        return df
    except Exception as e:
        last_exc = e

    # Manual line-based repair for malformed CSV
    try:
        from io import StringIO
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except Exception as e:
        raise RuntimeError(f"Failed to read file {path}: {e}\nfile preview: {_file_preview(path)}") from e

    repaired_records = []
    buf = ""
    quote_count = 0
    for i, ln in enumerate(lines):
        buf += ln
        quote_count = buf.count('"')
        if quote_count % 2 == 0:
            repaired_records.append(buf)
            buf = ""
            quote_count = 0
        else:
            continue
    if buf.strip() != "":
        repaired_records.append(buf)

    repaired_text = "\n".join(r.rstrip("\n") for r in repaired_records)

    try:
        df = pd.read_csv(StringIO(repaired_text), dtype=str, keep_default_na=False, na_values=[""], engine='python')
        return df
    except Exception as e:
        raise RuntimeError(
            f"All CSV parsing attempts failed for {path}.\n"
            f"Last exception: {e}\n"
            f"Previous exception: {last_exc}\n"
            f"File preview (size, head lines): {_file_preview(path)}"
        ) from e


# ---------------------------------------------------------------------------
# Probability Building Utilities
# ---------------------------------------------------------------------------

def letter_to_index(x: Union[str, float, None]) -> Optional[int]:
    """
    Convert answer letter/string to zero-based index.

    Args:
        x: Value to convert (e.g., 'A', 'B', '1', '2').

    Returns:
        Zero-based index (0-4) or None if invalid.
    """
    if pd.isna(x) or x == "":
        return None
    s = str(x).strip().upper()
    if s == "":
        return None
    if s in LETTER_TO_IDX:
        return LETTER_TO_IDX[s]
    try:
        return int(s)
    except Exception:
        return None


def parse_question_type(qt: Union[str, float, None]) -> int:
    """
    Extract number of choices from question type string.

    Args:
        qt: Question type string (e.g., '5-choice', '4-choice').

    Returns:
        Number of choices (1-5). Missing/invalid metadata raises.
    """
    if pd.isna(qt) or qt == "":
        raise ValueError("QuestionType is required to identify the actual option count")
    m = re.search(r'(\d+)', str(qt))
    if m and 1 <= int(m.group(1)) <= 5:
        return int(m.group(1))
    raise ValueError(f"Invalid QuestionType: {qt!r}")


def build_probs_array_from_row(
    row: pd.Series,
    K: int,
    suffix: str = "",
    from_logits: bool = False,
) -> np.ndarray:
    """
    Build probability array from prediction row.

    Args:
        row: DataFrame row with prediction columns.
        K: Number of choices.
        suffix: Column suffix ('_orig' or '_deg').
        from_logits: Apply softmax only when True. Default inputs are probabilities.

    Returns:
        Normalized probability array of shape (K,).
    """
    if not 1 <= K <= 5:
        raise ValueError("Option count must be in [1, 5]")
    vals = []
    for c in "ABCDE"[:K]:
        key = c + suffix
        v = row.get(key, "")
        if pd.isna(v) or str(v).strip() == "":
            raise ValueError(f"Missing option value: {key}")
        fv = float(str(v).replace(",", ""))
        vals.append(fv)
    convert = logits_to_probs if from_logits else normalize_probs
    return convert(vals)


def infer_pred_index(pred_field: Union[str, float, None], K: int) -> Optional[int]:
    """
    Infer predicted index from prediction field.

    Args:
        pred_field: Raw prediction value.
        K: Number of choices.

    Returns:
        Predicted index (0-based) or None.
    """
    if pred_field is None:
        return None
    s = str(pred_field).strip()
    if s == "":
        return None
    if s.upper() in LETTER_TO_IDX:
        idx = LETTER_TO_IDX[s.upper()]
        return idx if idx < K else None
    try:
        vi = int(float(s))
        if 1 <= vi <= K:
            return vi - 1
        if 0 <= vi < K:
            return vi
        return None
    except Exception:
        return None


def get_pred_change_type(orig_correct: Union[str, int], deg_correct: Union[str, int]) -> str:
    """
    Classify prediction change type.

    Args:
        orig_correct: Clean prediction correctness ('0' or '1').
        deg_correct: Corrupted prediction correctness ('0' or '1').

    Returns:
        Change type: 'RR' (both correct), 'RW' (clean→wrong),
                     'WR' (wrong→correct), 'WW' (both wrong).
    """
    try:
        o = int(float(orig_correct))
    except Exception:
        o = 0
    try:
        d = int(float(deg_correct))
    except Exception:
        d = 0

    if o == 1 and d == 1:
        return "RR"
    if o == 1 and d == 0:
        return "RW"
    if o == 0 and d == 1:
        return "WR"
    return "WW"


def strip_trailing_digit_suffix(idx: Union[str, None]) -> str:
    """
    Remove trailing _N suffix from index strings.

    Args:
        idx: Index string like '1823_2'.

    Returns:
        Base index like '1823'.
    """
    if idx is None:
        return ""
    s = str(idx).strip()
    m = re.match(r'^(.*)_\d+$', s)
    if m:
        return m.group(1)
    return s


# ---------------------------------------------------------------------------
# Per-Sample Metrics Computation
# ---------------------------------------------------------------------------

def compute_per_sample_metrics(
    probs_orig: np.ndarray,
    probs_deg: np.ndarray,
    preds_orig: np.ndarray,
    preds_deg: np.ndarray,
    labels: np.ndarray,
    choices_per_sample: List[int],
    gini_scores: List[float],
) -> Tuple[Dict[str, List], List[str]]:
    """
    Compute per-sample robustness metrics.

    Args:
        probs_orig: Clean probabilities (N x K).
        probs_deg: Corrupted probabilities (N x K).
        preds_orig: Clean predictions (N,).
        preds_deg: Corrupted predictions (N,).
        labels: Ground truth indices (N,).
        choices_per_sample: Number of choices per sample.
        gini_scores: Gini scores for weighting (N,).

    Returns:
        Tuple of (per_sample_dict, normalized_indices).
    """
    N = len(labels)
    dAcc_list, dS_list, dC_list, RAS_list = [], [], [], []
    top1_consistency_list, dConfidence_list = [], []
    dBrier_list, dNLL_list, JS_list = [], [], []
    abs_robustness_list, rel_robustness_list = [], []
    overconf_list, hesit_list = [], []
    S_O_list, C_O_list, C_O_deg_list = [], [], []
    pred_change_types = []
    normalized_indices = []

    for i in range(N):
        K_i = int(choices_per_sample[i])
        p_clean = probs_orig[i, :K_i]
        p_corrupt = probs_deg[i, :K_i]
        lbl = labels[i]
        true_idx = int(lbl) if lbl >= 0 else -1

        # Normalize index
        orig_idx = str(i)
        norm_idx = strip_trailing_digit_suffix(orig_idx)
        normalized_indices.append(norm_idx if norm_idx else orig_idx)

        if K_i < 2 or true_idx < 0 or true_idx >= K_i:
            dAcc_list.append(np.nan)
            dS_list.append(np.nan)
            dC_list.append(np.nan)
            RAS_list.append(np.nan)
            top1_consistency_list.append(np.nan)
            dConfidence_list.append(np.nan)
            dBrier_list.append(np.nan)
            dNLL_list.append(np.nan)
            JS_list.append(np.nan)
            abs_robustness_list.append(np.nan)
            rel_robustness_list.append(np.nan)
            overconf_list.append(np.nan)
            hesit_list.append(np.nan)
            S_O_list.append(np.nan)
            C_O_list.append(np.nan)
            C_O_deg_list.append(np.nan)
            pred_change_types.append("WW")
            continue

        # Compute metrics
        res = compute_metric_suite(p_clean, p_corrupt, true_idx)
        dAcc_list.append(res["dAcc"])
        dS_list.append(res["dS"])
        dC_list.append(res["dC"])
        RAS_list.append(res["RAS"])
        top1_consistency_list.append(res["top1_consistency"])
        dConfidence_list.append(res["dConfidence"])
        dBrier_list.append(res["dBrier"])
        dNLL_list.append(res["dNLL"])
        JS_list.append(res["JS"])
        abs_robustness_list.append(res["absolute_robustness"])
        rel_robustness_list.append(res["relative_robustness"])

        # Additional components
        dS_val, dC_val = res["dS"], res["dC"]
        overconf_list.append(max(0.0, dC_val) * max(0.0, -dS_val))
        hesit_list.append(max(0.0, dS_val) * max(0.0, -dC_val))

        # Clean entropy
        S_O_list.append(entropy(p_clean, K_i))

        # Per-sample ECE
        acc_clean = 1.0 if int(np.argmax(p_clean)) == true_idx else 0.0
        acc_corrupt = 1.0 if int(np.argmax(p_corrupt)) == true_idx else 0.0
        C_O_list.append(ece_single(np.max(p_clean), acc_clean))
        C_O_deg_list.append(ece_single(np.max(p_corrupt), acc_corrupt))

        # Prediction change type
        corr_o = "1" if preds_orig[i] == true_idx else "0"
        corr_d = "1" if preds_deg[i] == true_idx else "0"
        pred_change_types.append(get_pred_change_type(corr_o, corr_d))

    per_sample = {
        "dAcc": dAcc_list,
        "dS": dS_list,
        "dC": dC_list,
        "RAS": RAS_list,
        "top1_consistency": top1_consistency_list,
        "dConfidence": dConfidence_list,
        "dBrier": dBrier_list,
        "dNLL": dNLL_list,
        "JS": JS_list,
        "absolute_robustness": abs_robustness_list,
        "relative_robustness": rel_robustness_list,
        "overconfidence_penalty": overconf_list,
        "hesitation_penalty": hesit_list,
        "gini": gini_scores,
        "pred_change_type": pred_change_types,
        "S_O": S_O_list,
        "C_O": C_O_list,
        "C_O_deg": C_O_deg_list,
    }

    return per_sample, normalized_indices


# ---------------------------------------------------------------------------
# Dataset-Level Aggregation
# ---------------------------------------------------------------------------

def compute_dataset_metrics(
    per_sample: Dict[str, List],
    gini_scores: Optional[List[float]] = None,
    aggregation: str = "mean",
) -> Dict[str, float]:
    """
    Compute arithmetic means over valid samples.

    Args:
        per_sample: Per-sample metrics dictionary.
        gini_scores: Optional selection metadata, not evaluation weights.
        aggregation: "mean".

    Returns:
        Dict with dataset-level metrics.
    """
    if aggregation != "mean":
        raise ValueError("Only arithmetic-mean aggregation is supported")

    structural_mean = metric_mean

    dAcc_arr = np.array(per_sample["dAcc"], dtype=float)
    dS_arr = np.array(per_sample["dS"], dtype=float)
    dC_arr = np.array(per_sample["dC"], dtype=float)
    RAS_arr = np.array(per_sample["RAS"], dtype=float)
    top1_consistency_arr = np.array(per_sample["top1_consistency"], dtype=float)
    dConfidence_arr = np.array(per_sample["dConfidence"], dtype=float)
    dBrier_arr = np.array(per_sample["dBrier"], dtype=float)
    dNLL_arr = np.array(per_sample["dNLL"], dtype=float)
    JS_arr = np.array(per_sample["JS"], dtype=float)
    abs_robustness_arr = np.array(per_sample["absolute_robustness"], dtype=float)
    C_O_arr = np.array(per_sample["C_O"], dtype=float)
    C_O_deg_arr = np.array(per_sample["C_O_deg"], dtype=float)
    S_O_arr = np.array(per_sample["S_O"], dtype=float)

    # All per-sample metrics use the same arithmetic aggregation.
    mean_dAcc = float(np.nanmean(dAcc_arr))
    mean_dS = structural_mean(dS_arr)
    mean_dC = structural_mean(dC_arr)
    mean_RAS = structural_mean(RAS_arr)
    mean_top1_consistency = float(np.nanmean(top1_consistency_arr))
    mean_dConfidence = structural_mean(dConfidence_arr)
    mean_dBrier = structural_mean(dBrier_arr)
    mean_dNLL = structural_mean(dNLL_arr)
    mean_JS = structural_mean(JS_arr)
    absolute_robustness_score = float(np.nanmean(abs_robustness_arr))
    clean_accuracy = absolute_robustness_score - mean_dAcc
    relative_robustness_score = (
        absolute_robustness_score / clean_accuracy
        if clean_accuracy > 1e-12 else np.nan
    )
    ECE0 = structural_mean(C_O_arr)
    ECEd = structural_mean(C_O_deg_arr)
    mean_S_O = structural_mean(S_O_arr)
    mean_C_O = structural_mean(C_O_arr)
    mean_C_O_deg = structural_mean(C_O_deg_arr)

    return dict(
        mean_dAcc=mean_dAcc,
        mean_dS=mean_dS,
        mean_dC=mean_dC,
        mean_RAS=mean_RAS,
        mean_top1_consistency=mean_top1_consistency,
        mean_dConfidence=mean_dConfidence,
        mean_dBrier=mean_dBrier,
        mean_dNLL=mean_dNLL,
        mean_JS=mean_JS,
        absolute_robustness=absolute_robustness_score,
        relative_robustness=relative_robustness_score,
        ECE0=ECE0,
        ECEd=ECEd,
        dECE=ECEd - ECE0,
        mean_S_O=mean_S_O,
        mean_C_O=mean_C_O,
        mean_C_O_deg=mean_C_O_deg,
    )


# ---------------------------------------------------------------------------
# Main Processing Pipeline
# ---------------------------------------------------------------------------

def load_gini_json(path: str) -> Dict[str, float]:
    """
    Load Gini scores from JSON file.

    Args:
        path: Path to JSON file with average_gini_score.

    Returns:
        Dict mapping normalized index -> gini score.
    """
    gini_map = {}
    if path is None or not os.path.exists(path):
        return gini_map

    try:
        with open(path, 'r', encoding='utf-8') as f:
            gjson = json.load(f)

        for item in gjson:
            idx = str(item.get("index", ""))
            try:
                gv = float(item.get("average_gini_score", np.nan))
            except Exception:
                gv = np.nan
            gini_map[idx] = gv
        print(f"Loaded gini JSON: {len(gini_map)} entries from {path}")
    except Exception as e:
        print(f"Warning: failed to load gini json '{path}': {e}")

    return gini_map


def process_single_distortion(
    distortion_dir: Path,
    distortion: str,
    gini_map: Dict[str, float],
    verbose: bool = True,
    from_logits: bool = False,
    aggregation: str = "mean",
) -> Optional[Dict]:
    """
    Process all severity levels for a single distortion type.

    Args:
        distortion_dir: Path to distortion folder containing CSV files.
        distortion: Distortion name.
        gini_map: Gini score lookup dict.
        verbose: Print progress info.

    Returns:
        Dict with per-sample and dataset metrics, or None on error.
    """
    # Find CSV files
    csvs = sorted(distortion_dir.glob("*.csv"))
    if not csvs:
        if verbose:
            print(f"   No CSV found, skipping")
        return None

    # Map severity -> path
    sev_map = {}
    for c in csvs:
        m = re.search(r'_(\d+)\.csv$', c.name)
        if m:
            sev_map[int(m.group(1))] = c

    if 0 not in sev_map:
        if verbose:
            print(f"   Clean file (_0.csv) not found, skipping")
        return None

    # Load clean data
    df_clean = read_csv_safe(sev_map[0])
    idx_col = find_col(df_clean, ['Index', 'index'])
    if idx_col is None:
        raise RuntimeError(f"{sev_map[0]}: Missing 'Index' column")

    # Rename for consistency
    if idx_col != 'Index':
        df_clean = df_clean.rename(columns={idx_col: 'Index'})
    df_clean['Index'] = df_clean['Index'].astype(str)
    # Some prediction exports omit a trailing variant suffix (for example,
    # ``1823_2`` becomes ``1823``). Match on the normalized sample identity so
    # those rows are not silently dropped from the clean/corrupted join.
    df_clean['_NormalizedIndex'] = df_clean['Index'].map(strip_trailing_digit_suffix)
    if df_clean['_NormalizedIndex'].duplicated().any():
        duplicates = (
            df_clean.loc[
                df_clean['_NormalizedIndex'].duplicated(keep=False),
                '_NormalizedIndex',
            ]
            .drop_duplicates()
            .tolist()
        )
        raise RuntimeError(
            f"{sev_map[0]}: duplicate normalized Index values: {duplicates[:10]}"
        )

    results = {}

    for sev, deg_path in sorted(sev_map.items()):
        if sev == 0:
            continue

        # Load corrupted data
        df_deg = read_csv_safe(deg_path)
        idx_col_deg = find_col(df_deg, ['Index', 'index'])
        if idx_col_deg is None:
            if verbose:
                print(f"   {deg_path.name}: Missing Index column, skipping")
            continue

        if idx_col_deg != 'Index':
            df_deg = df_deg.rename(columns={idx_col_deg: 'Index'})
        df_deg['Index'] = df_deg['Index'].astype(str)
        df_deg['_NormalizedIndex'] = df_deg['Index'].map(
            strip_trailing_digit_suffix
        )
        if df_deg['_NormalizedIndex'].duplicated().any():
            duplicates = (
                df_deg.loc[
                    df_deg['_NormalizedIndex'].duplicated(keep=False),
                    '_NormalizedIndex',
                ]
                .drop_duplicates()
                .tolist()
            )
            raise RuntimeError(
                f"{deg_path}: duplicate normalized Index values: {duplicates[:10]}"
            )

        # Merge clean and corrupted
        df_merged = pd.merge(
            df_clean, df_deg,
            on='_NormalizedIndex',
            suffixes=('_orig', '_deg'),
            how='inner',
            validate='one_to_one'
        )

        if df_merged.shape[0] == 0:
            if verbose:
                print(f"   No matching samples for severity {sev}")
            continue
        if len(df_merged) != len(df_clean) or len(df_merged) != len(df_deg):
            clean_only = sorted(
                set(df_clean['_NormalizedIndex'])
                - set(df_deg['_NormalizedIndex'])
            )
            corrupt_only = sorted(
                set(df_deg['_NormalizedIndex'])
                - set(df_clean['_NormalizedIndex'])
            )
            raise RuntimeError(
                f"{deg_path}: incomplete normalized Index match "
                f"({len(df_merged)}/{len(df_clean)} clean, "
                f"{len(df_merged)}/{len(df_deg)} corrupted); "
                f"clean-only={clean_only[:10]}, "
                f"corrupted-only={corrupt_only[:10]}"
            )

        # Downstream metric code expects a single canonical Index column. The
        # saved per-sample CSV intentionally retains row positions (0..N-1)
        # for compatibility with existing released artifacts.
        df_merged['Index'] = df_merged['_NormalizedIndex']

        # Build arrays
        N = len(df_merged)
        maxK = 5
        ks = []

        probs_orig = np.zeros((N, maxK), dtype=float)
        probs_deg = np.zeros((N, maxK), dtype=float)
        preds_orig = np.zeros((N,), dtype=int)
        preds_deg = np.zeros((N,), dtype=int)
        labels = np.full((N,), -1, dtype=int)
        conf_orig = np.zeros((N,), dtype=float)
        conf_deg = np.zeros((N,), dtype=float)
        indices = []
        gini_scores = []
        choices_per_sample = []

        for i, row in df_merged.iterrows():
            idx = str(row.get('Index', ''))
            indices.append(idx)

            qt = row.get('QuestionType_orig', row.get('QuestionType', None))
            K = parse_question_type(qt)
            ks.append(K)

            # Build probabilities
            p_orig = build_probs_array_from_row(row, K, suffix='_orig', from_logits=from_logits)
            p_deg = build_probs_array_from_row(row, K, suffix='_deg', from_logits=from_logits)

            probs_orig[i, :K] = p_orig
            probs_deg[i, :K] = p_deg
            probs_orig[i, K:] = 0
            probs_deg[i, K:] = 0

            # Predictions
            po = row.get('Pred_orig', row.get('Pred', ''))
            pd_ = row.get('Pred_deg', row.get('Pred', ''))
            pred_orig = infer_pred_index(po, K)
            pred_deg = infer_pred_index(pd_, K)
            preds_orig[i] = int(np.argmax(p_orig)) if pred_orig is None else pred_orig
            preds_deg[i] = int(np.argmax(p_deg)) if pred_deg is None else pred_deg

            # Labels
            gt = row.get('GT_orig', row.get('GT', ''))
            gidx = letter_to_index(gt)
            labels[i] = int(gidx) if gidx is not None else -1

            # Confidence
            conf_orig[i] = float(np.max(p_orig[:K]))
            conf_deg[i] = float(np.max(p_deg[:K]))

            # Gini score lookup
            norm_key = strip_trailing_digit_suffix(idx)
            val = gini_map.get(norm_key, np.nan)
            gini_scores.append(val)

            choices_per_sample.append(K)

        # Compute per-sample metrics
        per_sample, norm_indices = compute_per_sample_metrics(
            probs_orig, probs_deg,
            preds_orig, preds_deg,
            labels, choices_per_sample,
            gini_scores
        )

        # Compute dataset-level metrics
        dataset_metrics = compute_dataset_metrics(per_sample, gini_scores, aggregation=aggregation)

        # Add accuracy metrics
        mask_valid = labels >= 0
        if np.any(mask_valid):
            acc_orig = float(np.mean(preds_orig[mask_valid] == labels[mask_valid]))
            acc_deg = float(np.mean(preds_deg[mask_valid] == labels[mask_valid]))
        else:
            acc_orig = np.nan
            acc_deg = np.nan

        dAcc = acc_deg - acc_orig if not (np.isnan(acc_orig) or np.isnan(acc_deg)) else np.nan

        results[sev] = {
            "distortion": distortion,
            "severity": sev,
            "num_samples": N,
            "input_type": "logits" if from_logits else "probabilities",
            "aggregation": aggregation,
            "accuracy_orig": acc_orig,
            "accuracy_deg": acc_deg,
            "dAccuracy": dAcc,
            **dataset_metrics,
            "indices": indices,
            "norm_indices": norm_indices,
            "per_sample": per_sample,
        }

    return results


def process_robustness_results(
    root_dir: str,
    out_dir: str,
    gini_json_path: Optional[str] = None,
    verbose: bool = True,
    save_per_sample: bool = True,
    from_logits: bool = False,
    aggregation: str = "mean",
) -> pd.DataFrame:
    """
    Process model prediction results and generate robustness metrics summary.

    Args:
        root_dir: Root directory containing distortion subdirectories with CSV files.
                  Expected structure: root_dir/{distortion}/{model}_{distortion}_{severity}.csv
        out_dir: Output directory for results.
        gini_json_path: Optional per-sample selection metadata.
        verbose: Print progress information.
        save_per_sample: If True, save per-sample CSV for each distortion/severity.
        from_logits: Set True only for raw option logits in CSV columns A-E.
        aggregation: "mean".

    Returns:
        DataFrame with dataset-level summary for each distortion/severity.

    Example:
        >>> df = process_robustness_results(
        ...     root_dir="results/model_predictions/Qwen2.5-VL",
        ...     out_dir="results/robustness/Qwen2.5-VL",
        ...     gini_json_path="results/selection/average_gini_score.json"
        ... )
    """
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"root_dir not found: {root_dir}")

    out_dir = Path(out_dir)
    per_sample_dir = out_dir / "per_sample"
    per_sample_dir.mkdir(parents=True, exist_ok=True)

    # Load Gini scores
    gini_map = load_gini_json(gini_json_path) if gini_json_path else {}

    summary_rows = []

    # Iterate over distortion folders
    for distortion_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        distortion = distortion_dir.name
        if verbose:
            print(f"\n-> Processing distortion: {distortion}")

        results = process_single_distortion(
            distortion_dir=distortion_dir,
            distortion=distortion,
            gini_map=gini_map,
            verbose=verbose,
            from_logits=from_logits,
            aggregation=aggregation,
        )

        if results is None:
            continue

        for sev, result in sorted(results.items()):
            # Save per-sample CSV if requested
            if save_per_sample:
                per_df = pd.DataFrame({
                    'Index': result['norm_indices'],
                    'dAcc': result['per_sample']['dAcc'],
                    'dS': result['per_sample']['dS'],
                    'dC': result['per_sample']['dC'],
                    'RAS': result['per_sample']['RAS'],
                    'top1_consistency': result['per_sample']['top1_consistency'],
                    'dConfidence': result['per_sample']['dConfidence'],
                    'dBrier': result['per_sample']['dBrier'],
                    'dNLL': result['per_sample']['dNLL'],
                    'JS': result['per_sample']['JS'],
                    'absolute_robustness': result['per_sample']['absolute_robustness'],
                    'relative_robustness': result['per_sample']['relative_robustness'],
                    'overconfidence_penalty': result['per_sample']['overconfidence_penalty'],
                    'hesitation_penalty': result['per_sample']['hesitation_penalty'],
                    'gini': result['per_sample']['gini'],
                    'pred_change_type': result['per_sample']['pred_change_type'],
                    'S_O': result['per_sample']['S_O'],
                    'C_O': result['per_sample']['C_O'],
                })
                per_csv_path = per_sample_dir / f"{distortion}__sev{sev}.csv"
                per_df.to_csv(per_csv_path, index=False)
                if verbose:
                    print(f"   Saved per-sample: {per_csv_path.name}")

            # Add to summary
            row = {
                'distortion': result['distortion'],
                'severity': result['severity'],
                'num_samples': result['num_samples'],
                'input_type': result['input_type'],
                'aggregation': result['aggregation'],
                'accuracy_orig': result['accuracy_orig'],
                'accuracy_deg': result['accuracy_deg'],
                'dAccuracy': result['dAccuracy'],
                'mean_dS': result['mean_dS'],
                'mean_dC': result['mean_dC'],
                'mean_RAS': result['mean_RAS'],
                'mean_top1_consistency': result['mean_top1_consistency'],
                'mean_dConfidence': result['mean_dConfidence'],
                'mean_dBrier': result['mean_dBrier'],
                'mean_dNLL': result['mean_dNLL'],
                'mean_JS': result['mean_JS'],
                'absolute_robustness': result['absolute_robustness'],
                'relative_robustness': result['relative_robustness'],
                'ECE0': result['ECE0'],
                'ECEd': result['ECEd'],
                'dECE': result['dECE'],
                'mean_S_O': result['mean_S_O'],
                'mean_C_O': result['mean_C_O'],
                'mean_C_O_deg': result['mean_C_O_deg'],
            }
            summary_rows.append(row)

    # Save summary
    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_path = out_dir / "summary_by_distortion.csv"
        summary_df.to_csv(summary_path, index=False)
        if verbose:
            print(f"\nSaved summary: {summary_path}")
    else:
        if verbose:
            print("No results to save")
        summary_df = pd.DataFrame()

    if verbose:
        print(f"All done. Output directory: {out_dir}")

    return summary_df


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main():
    """Command-line interface for summary generation."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Process model prediction results for robustness metrics"
    )
    parser.add_argument(
        "--root_dir",
        type=str,
        required=True,
        help="Root directory containing distortion subdirectories with CSV files"
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        required=True,
        help="Output directory for results"
    )
    parser.add_argument(
        "--gini_json",
        type=str,
        default=None,
        help="Path to JSON with average_gini_score"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Print progress info"
    )

    parser.add_argument("--from_logits", action="store_true", help="Input A-E columns contain logits, not probabilities")
    parser.add_argument("--aggregation", choices=("mean",), default="mean",
                        help="Arithmetic mean")
    args = parser.parse_args()

    process_robustness_results(
        root_dir=args.root_dir,
        out_dir=args.out_dir,
        gini_json_path=args.gini_json,
        verbose=args.verbose,
        from_logits=args.from_logits,
        aggregation=args.aggregation,
    )


if __name__ == "__main__":
    main()
