# Input Templates

These files show the expected schemas for public Bench-C analyses. Copy the
column names/JSON structure when preparing real results. Do not treat these
templates as experimental evidence.

- `prediction_csv_template.csv`: per-severity model prediction CSV read by `src.summary`; place files under `results/model_predictions/<model>/<distortion>/` with names ending `_0.csv` to `_5.csv`.
- `src.inspect_existing_results`: first-pass inspector for external result folders with option-wise logits or probabilities.
- `existing_result_mapping_template.json`: mapping file for `src.convert_existing_results`; set `option_mode` to `logits` when option columns are raw logits.
- `src.convert_existing_results`: converts external result files into the prediction CSV schema after inspection and mapping.
- `src.prepare_prediction_csv`: helper for converting `src.evaluate` outputs into the prediction CSV schema above.
- `summary_by_distortion_template.csv`: input for `src.metric_comparison`.
- `end_scores_template.csv`: input for `src.selection_sensitivity`.
- `src.prepare_selector_input`: helper for building a non-evidence selector-score scaffold from the fixed candidate/Bench-C TSVs.
- `gpt4o_sampling_template.json`: input for `src.blackbox_sampling`.
- `src.prepare_blackbox_pilot`: helper for creating a fixed-split, cost-control API pilot TSV from the official Bench-C TSV.
