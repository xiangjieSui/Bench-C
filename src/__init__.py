"""
Bench-C corruption robustness diagnostics for VLMs.

Modules:
    utils           - Shared utilities + Gini score computation
    metrics         - Lightweight per-sample metrics (entropy, ECE, RAS)
    robustness      - Robustness evaluation with CorruptionRobustnessEvaluator
    summary         - Process and aggregate robustness evaluation results
    extract         - Extract discriminative questions from datasets
    sample_selection - CLIP-based semantic sample selection
    corruption      - Visual corruption processors
    evaluate        - Bench-C evaluation interface for VLMs (local/API)
"""

__all__ = [
    "utils",
    "metrics",
    "robustness",
    "summary",
    "extract",
    "sample_selection",
    "corruption",
    "evaluate",
    "diagnostic_views",
    "blackbox_sampling",
    "selection_sensitivity",
    "selection_diagnostics",
    "prepare_prediction_csv",
    "prepare_corrupted_tsv",
    "materialize_tsv_images",
    "inspect_existing_results",
    "convert_existing_results",
]
