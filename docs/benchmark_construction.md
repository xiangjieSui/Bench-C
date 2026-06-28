# Bench-C Construction Reproducibility

Bench-C is released with two levels of reproducibility:

1. Exact split reconstruction from the released candidate pool and official split.
2. Selection-provenance inspection from released selector scores.

The exact public testbed is `data/bench_c/bench_c.tsv`. The full candidate pool
is `data/candidate_sets/candidate_sets.tsv`.

## Exact Split Reconstruction

Run:

```bash
python -m src.reproduce_bench_c_construction \
  --candidate-tsv data/candidate_sets/candidate_sets.tsv \
  --selector-scores results/selection/end_scores.csv \
  --official-tsv data/bench_c/bench_c.tsv \
  --output-tsv /tmp/bench_c_rebuilt.tsv \
  --report-json /tmp/bench_c_rebuild_report.json
```

Expected report fields:

- `status`: `matched_official_split`
- `reconstructed_rows`: `849`
- `index_set_matches_official`: `true`
- `row_order_matches_official`: `true`

The script uses the official TSV index list for exact reconstruction when
`--official-tsv` is provided. `results/selection/end_scores.csv` is still read
and summarized so readers can inspect selector-score provenance.

## Selector Score Scaffold

`src.prepare_selector_input` joins the candidate pool with the released split
and optionally merges real score CSVs:

```bash
python -m src.prepare_selector_input \
  --candidate-tsv data/candidate_sets/candidate_sets.tsv \
  --selected-tsv data/bench_c/bench_c.tsv \
  --output-csv results/selection/end_scores_reconstructed.csv \
  --score-csvs results/selection/end_scores.csv
```

`--score-csvs` merges selector/Gini/semantic score columns by `index`. Without
it, the output only marks `is_selected`; that scaffold is useful for auditing
membership but not enough to explain the selection scores.

## Full Score Recalculation

The low-level scoring and selection utilities remain public in `src/`, including
`sample_selection.py`, `prepare_selector_input.py`, and `extract.py`. Exact split
reconstruction should rely on released split artifacts because model versions,
feature extractors, and local caches can drift across environments.
