# Reproduction Guide

## Environment

Create the environment from `environment.yml`, then run commands from the
repository root:

```bash
conda env create -f environment.yml
conda activate bench-c
```

## Reconstruct Bench-C

```bash
python -m src.reproduce_bench_c_construction \
  --candidate-tsv data/candidate_sets/candidate_sets.tsv \
  --selector-scores results/selection/end_scores.csv \
  --official-tsv data/bench_c/bench_c.tsv \
  --output-tsv /tmp/bench_c_rebuilt.tsv \
  --report-json /tmp/bench_c_rebuild_report.json
```

The report should show `matched_official_split` and 849 reconstructed rows.

## Generate Corrupted Images

```bash
python -m src.corruption.pipeline \
  --tsv data/bench_c/bench_c.tsv \
  --image-dir data/bench_c/bench_c_pictures/discriminative_bench \
  --output-root data/bench_c_corrupted \
  --levels 1 2 3 4 5 \
  --skip-existing
```

Corrupted images are not distributed as a separate payload; generate them
locally from the clean Bench-C images.

## Reproduce Summary Analyses

Optional released result summaries, when provided, follow this layout:

- `results/metric_comparison_from_logit_gini_full/`
- `results/selection_sensitivity/`
- `results/selection_diagnostics_existing/`
- `results/statistical_significance/`
- `results/task_family_diagnostics/`
- `results/blackbox/`

Raw model predictions and logits are not required for the public testbed release.

## Sanity Checks

```bash
python -m src.corruption.pipeline --help
python -m pytest tests -q
```

If the active environment does not include `pytest`, the public smoke tests can
also be run with the standard library:

```bash
python -m unittest tests.test_public_reproducibility -v
```
