<div align="center">

# Bench-C: Corruption Robustness Diagnostics for VLMs

**A diagnostic testbed for understanding how visual corruptions change VLM prediction structure.**

[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](environment.yml)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Testbed](https://img.shields.io/badge/testbed-Bench--C-blueviolet.svg)](#2-bench-c)
[![Paper](https://img.shields.io/badge/paper-arXiv%3A2511.19032-b31b1b.svg)](https://arxiv.org/abs/2511.19032)

[📄 Paper](https://arxiv.org/abs/2511.19032) |
[📦 Data](#data-download) |
[🗂️ Dataset Card](docs/bench_c_dataset_card.md) |
[🧪 Model Diagnosis](#3-diagnose-models-with-bench-c) |
[📊 Analysis Views](#4-analysis-and-visualization)

</div>

This repository contains the public code for **Bench-C**, a corruption
robustness diagnostic testbed for vision-language models (VLMs). Bench-C is
designed to diagnose how visual corruptions change a model's prediction
structure, with emphasis on distribution-level diagnosis beyond leaderboard
ranking.

<a id="table-of-contents"></a>

## 📚 Table of Contents

- [1. Overview](#1-overview)
- [2. Bench-C](#2-bench-c)
- [3. Diagnose Models With Bench-C](#3-diagnose-models-with-bench-c)
- [4. Analysis and Visualization](#4-analysis-and-visualization)
- [Citation](#citation)
- [License](#license)

<a id="1-overview"></a>

## 🔎 1. Overview

Bench-C provides a fixed multiple-choice testbed, corruption utilities, model
evaluation interfaces, RAS-based diagnostic metrics, black-box distribution
estimation, and analysis views for coarse-to-fine robustness diagnosis.

<table>
  <tr>
    <th>Component</th>
    <th>What It Provides</th>
  </tr>
  <tr>
    <td>📦 <b>Bench-C testbed</b></td>
    <td><sub>849 selected MCQ samples with 19 corruptions and 5 severity levels.</sub></td>
  </tr>
  <tr>
    <td>🧪 <b>Evaluation interface</b></td>
    <td><sub>Open-source direct logits/likelihood scores and black-box sampling-based distributions.</sub></td>
  </tr>
  <tr>
    <td>📐 <b>Core diagnostics</b></td>
    <td><sub><code>dAcc</code>, <code>dS</code>, <code>dC</code>, and <code>RAS</code> for paired clean-corrupted analysis.</sub></td>
  </tr>
  <tr>
    <td>📊 <b>Analysis views</b></td>
    <td><sub>Aggregate, state, trajectory, component, and severity-conditioned summaries.</sub></td>
  </tr>
</table>

The workflow is:

1. Download or reconstruct the Bench-C testbed.
2. Evaluate clean and corrupted inputs with option distributions.
3. Compute response-level and structure-level robustness metrics.
4. Generate diagnostic views that explain where robustness changes occur.

Core diagnostic metrics:

| Metric | Full Name | Description |
|---|---|---|
| `dAcc` | Accuracy Shift | Change in accuracy from clean to corrupted inputs. |
| `dS` | Uncertainty Shift | Change in normalized predictive entropy. |
| `dC` | Calibration Shift | Change in per-sample confidence-correctness error. |
| `RAS` | Robustness Alignment Score | Paired diagnostic summary combining reliability and uncertainty direction. |

Top-1 consistency and confidence shift are available as auxiliary diagnostic
signals.

<a id="2-bench-c"></a>

## 📦 2. Bench-C

<a id="testbed-composition"></a>

### 🧩 Testbed Composition

Bench-C contains **849** selected multiple-choice samples. Under the official
protocol, these clean samples yield **80,655** corrupted instances
(`849 × 19 × 5`) across 19 corruption types and 5 severity levels. The released
TSV contains 129 fine-grained `category` values and 28 coarser `l2-category`
values. Each row includes a question, answer options, the ground-truth answer,
category metadata, and image information.

TSV fields:

| Field | Meaning |
|---|---|
| `index` | Question identifier. |
| `question` | Question text. |
| `hint` | Optional hint. |
| `A`-`E` | Answer options. |
| `answer` | Ground-truth option label. |
| `category` | Fine-grained task category. |
| `l2-category` | Coarse task category. |
| `image` | Image filename or embedded image payload. |
| `image_path` | Local image path. |

See `docs/bench_c_dataset_card.md` for a compact dataset card. Regenerate it
with:

```bash
python -m src.dataset_card --output-dir docs
```

Category coverage can be inspected with the selection diagnostics described in
[Analysis and Visualization](#4-analysis-and-visualization).

**Category-wise sample distribution in Bench-C.** Light-gray bars show the
candidate pool counts and hatched bars show the selected Bench-C counts.

<p align="center">
  <img src="docs/assets/readme/eccv_fig_b3_category_distribution_chart.png" width="960" alt="Category-wise sample distribution in Bench-C">
</p>

<a id="candidate-set-source"></a>

### 🗂️ Candidate Set Source

Bench-C is selected from a released **4000-question candidate pool** stored at
`data/candidate_sets/candidate_sets.tsv`. The public release separates the
fixed 849-sample Bench-C testbed from the candidate pool so users can inspect
the selection process and reproduce the released split.

Selection provenance is stored in `results/selection/end_scores.csv`, including
candidate metadata, Gini-based corruption-responsiveness scores, semantic
scores when available, and selector-model score columns such as `InternVL3`,
`Moondream2`, and `ovis2_1B`.

<a id="corruption-protocol"></a>

### 🌫️ Corruption Protocol

The official protocol uses **19** single-corruption types and **5** severity
levels:

```text
brightness, contrast, defocus_blur, elastic_transform, fog, frost,
gaussian_blur, gaussian_noise, glass_blur, impulse_noise, jpeg_compression,
motion_blur, pixelate, saturate, shot_noise, snow, spatter, speckle_noise,
zoom_blur
```

Severity levels are `1` to `5`. Clean inputs are treated as severity `0` during
model evaluation and metric computation.

<a id="data-download"></a>

### ⬇️ Data Download

| Resource | Link |
|---|---|
| Bench-C TSV / image payload | [Google Drive](https://drive.google.com/drive/folders/1qsIbsNMok63PCERwDTCbLic80D2GFkeV) |
| Candidate set TSV / image payload | [Google Drive](https://drive.google.com/drive/folders/1hiJdeR7AjsrJ7_gmESNjrkD3RGDmSX1f) |

After downloading, place files under the local paths used by the commands
below.

Expected layout:

```text
data/
  bench_c/
    bench_c.tsv
    bench_c_pictures/
      discriminative_bench/
  candidate_sets/
    candidate_sets.tsv
  bench_c_corrupted/
    {distortion}/{severity}/
```

Corrupted images are not distributed as a separate payload because of their
size. Generate them locally with the fixed corruption protocol in
[Analysis and Visualization](#4-analysis-and-visualization).

<a id="reproduce-bench-c-construction"></a>

### 🛠️ Reproduce Bench-C Construction

Bench-C selection is based on corruption-induced prediction inconsistency over
candidate samples. The public reconstruction path has three steps.

<p align="center">
  <img src="docs/assets/readme/benchmark_construction_pipeline.png" width="780" alt="Bench-C construction pipeline">
</p>

**Step 1: evaluate candidate samples under corruptions.**

Run candidate-set evaluations for the selected VLMs and corruption severities.
The low-level utility expects per-model prediction shards and computes
per-question Gini impurity:

```python
from src.utils import compute_gini_scores_from_shards, save_gini_summary

gini_dict, distortions, indices = compute_gini_scores_from_shards(
    root_dir="/path/to/model_results",
    expect_shards=5  # Explicitly reads severity suffixes 1-5, never clean suffix 0.
)

save_gini_summary(
    gini_dict,
    distortions,
    indices,
    "/path/to/output/gini_summary_model.txt",
)
```

**Step 2: score corruption responsiveness.**

Merge model-level Gini scores and combine them with optional text-image
selection scores:

```python
from src.utils import (
    combine_gini_with_text_image_score,
    filter_above_mean,
    merge_gini_scores,
)

merge_gini_scores(
    file_paths={
        "ModelA": "gini_summary_ModelA.txt",
        "ModelB": "gini_summary_ModelB.txt",
        "ModelC": "gini_summary_ModelC.txt",
    },
    output_path="merged_gini.csv",
)

combine_gini_with_text_image_score(
    csv_path="merged_gini.csv",
    txt_path="text_image_similarity.txt",
    out_path="end_scores.csv",
)

filter_above_mean(
    input_csv="end_scores.csv",
    output_csv="selected_questions.csv",
)
```

**Step 3: extract the fixed Bench-C split.**

Use the selected question indices to extract the official testbed:

```python
from src.extract import extract_discriminative_questions

extract_discriminative_questions(
    tsv_folder="/path/to/candidate_set",
    json_path="selected_questions.json",
    output_dir="/path/to/bench_c",
    distortions=[
        "brightness", "contrast", "defocus_blur", "elastic_transform",
        "fog", "frost", "gaussian_blur", "gaussian_noise", "glass_blur",
        "impulse_noise", "jpeg_compression", "motion_blur", "pixelate",
        "saturate", "shot_noise", "snow", "spatter", "speckle_noise",
        "zoom_blur",
    ],
    levels=[1, 2, 3, 4, 5],
)
```

For exact public split reconstruction from released files:

```bash
python -m src.reproduce_bench_c_construction \
  --candidate-tsv data/candidate_sets/candidate_sets.tsv \
  --selector-scores results/selection/end_scores.csv \
  --official-tsv data/bench_c/bench_c.tsv \
  --output-tsv /tmp/bench_c_rebuilt.tsv \
  --report-json /tmp/bench_c_rebuild_report.json
```

The expected report status is `matched_official_split`.

<a id="3-diagnose-models-with-bench-c"></a>

## 🧪 3. Diagnose Models With Bench-C

`src.evaluate` collects model answers and option distributions. Open-source
models should use direct option logits or likelihood scores whenever available.
Closed-source or black-box APIs can use repeated sampling to estimate the
answer distribution.

<a id="environment"></a>

### ⚙️ Environment

```bash
conda env create -f environment.yml
conda activate bench-c
```

Install optional model backends as needed:

```bash
pip install vllm
```

<a id="open-source-models-direct-logits"></a>

### 🔓 Open-Source Models: Direct Logits

For HuggingFace-compatible open-source VLMs:

```bash
python -m src.evaluate \
  --tsv data/bench_c/bench_c.tsv \
  --mode local \
  --backend hf \
  --model_path /path/to/Qwen2-VL-2B-Instruct \
  --image_root data/bench_c/bench_c_pictures/discriminative_bench \
  --distribution_mode auto \
  --output results/local/qwen2vl_logits.json \
  --save_csv
```

`--distribution_mode auto` first computes option-level logits or likelihood
scores and applies softmax over the valid options. Sampling is used only when
direct option scores are unavailable. The output records
`distribution_source=logits` or `distribution_source=sampling`.

Option-score normalization uses temperature 0.5 for two valid options and 0.3
for three to five valid options. The same rule applies to clean and corrupted
inputs and to raw logits imported for analysis. Existing probability vectors
and sampling frequencies are not temperature-scaled. This normalization
temperature is separate from the decoding temperature (`--temperature`) and
the black-box sampling temperature (`--sampling_temperature`).

Image dimensions and preprocessing follow each model's processor configuration;
no shared input resolution is imposed. Use the same checkpoint, processor, and
input settings for clean and corrupted evaluations. For vLLM, the processor is
configured by the model server.

<a id="local-vllm-server"></a>

### 🚀 Local vLLM Server

Start a local OpenAI-compatible vLLM server:

```bash
vllm serve Qwen/Qwen2-VL-7B-Instruct --host 0.0.0.0 --port 8000
```

Evaluate through the server:

```bash
python -m src.evaluate \
  --tsv data/bench_c/bench_c.tsv \
  --mode local \
  --backend vllm \
  --model_path Qwen/Qwen2-VL-7B-Instruct \
  --api_base http://localhost:8000/v1 \
  --distribution_mode auto \
  --output results/local/qwen2vl_vllm.json \
  --save_csv
```

<a id="closed-source-models-sampling-based-estimation"></a>

### 🔁 Closed-Source Models: Sampling-Based Estimation

For APIs that do not expose option logits, use repeated stochastic decoding to
estimate option distributions. `src.prepare_blackbox_pilot` is optional: it
samples a smaller TSV from Bench-C to reduce API cost during pilot runs.

```bash
python -m src.prepare_blackbox_pilot \
  --bench-tsv data/bench_c/bench_c.tsv \
  --output-tsv results/blackbox/bench_c_blackbox_pilot.tsv \
  --size 100 \
  --seed 0
```

Run the pilot split:

```bash
python -m src.evaluate \
  --tsv results/blackbox/bench_c_blackbox_pilot.tsv \
  --mode api \
  --backend openai \
  --api_base https://api.openai.com/v1 \
  --api_key $OPENAI_API_KEY \
  --model gpt-4o \
  --distribution_mode sampling \
  --sample_count 32 \
  --sampling_temperature 0.7 \
  --output results/blackbox/gpt4o_sampling.json \
  --save_csv
```

For full clean Bench-C evaluation, skip `src.prepare_blackbox_pilot` and pass
the full TSV directly:

```bash
python -m src.evaluate \
  --tsv data/bench_c/bench_c.tsv \
  --mode api \
  --backend openai \
  --api_base https://api.openai.com/v1 \
  --api_key $OPENAI_API_KEY \
  --model gpt-4o \
  --distribution_mode sampling \
  --sample_count 32 \
  --sampling_temperature 0.7 \
  --output results/blackbox/gpt4o_full_clean_sampling.json \
  --save_csv
```

Claude and other black-box APIs can use the same sampling mode:

```bash
python -m src.evaluate \
  --tsv results/blackbox/bench_c_blackbox_pilot.tsv \
  --mode api \
  --backend claude \
  --api_key $ANTHROPIC_API_KEY \
  --model claude-sonnet-4-20250514 \
  --distribution_mode sampling \
  --sample_count 32 \
  --output results/blackbox/claude_sampling.json \
  --save_csv
```

Summarize sampling quality and metadata:

```bash
python -m src.blackbox_sampling \
  --sampling results/blackbox/gpt4o_sampling.json \
  --output-dir results/blackbox
```

The same interface supports black-box evaluation by estimating option
distributions from repeated samples when direct logits are unavailable.

Closed-source VLM evaluation:

| Model | # of Samples | Acc. | ΔAcc. | RAS |
|---|---:|---:|---:|---:|
| ChatGPT-4 Omni | 100 × 19 × 5 | 0.680 | -0.076 | -0.106 |
| Qwen3-VL-Plus | 100 × 19 × 5 | 0.679 | -0.084 | -0.117 |
| Qwen3-VL-Plus-Logit | 100 × 1 × 5 | 0.690 | -0.022 | -0.037 |
| Qwen3-VL-Plus-Sampling | 100 × 1 × 5 | 0.680 | -0.027 | -0.036 |

`# of Samples` follows `# of MCQs × # of corruption types × # of severity levels`.

<a id="evaluation-output-format"></a>

### 🧾 Evaluation Output Format

`src.evaluate` writes a `.json` result file and, with `--save_csv`, a
per-sample CSV.

Summary fields include:

```json
{
  "model_name": "HF//path/to/model",
  "total_samples": 849,
  "correct_count": 560,
  "accuracy": 0.6596,
  "latency_avg_ms": 210.4,
  "errors": 0
}
```

Per-sample fields include:

```json
{
  "index": "5",
  "gt_label": "B",
  "pred_label": "B",
  "confidence": 0.9516,
  "option_distribution": {"A": 0.0484, "B": 0.9516},
  "distribution_source": "logits",
  "is_correct": true
}
```

<a id="ras-and-core-metrics"></a>

### 📐 RAS and Core Metrics

RAS is an interpretable paired diagnostic summary. It compares clean and
corrupted option distributions for the same sample and fixed valid option set.
`dC` is the reliability anchor, while `dS` records the direction of uncertainty
change.

Use `src.metrics` for a single paired example:

```python
import numpy as np
from src.metrics import compute_metrics

p_clean = np.array([0.90, 0.05, 0.03, 0.02])
p_corrupt = np.array([0.40, 0.30, 0.20, 0.10])
true_idx = 0

metrics = compute_metrics(p_clean, p_corrupt, true_idx)
print(metrics)
```

Each vector must contain only the question's valid options. For right-padded
vectors, pass `num_options=K` to `compute_metrics` or `compute_metric_suite`.
Entropy is normalized by `log(K)`, using the actual option count, not the padded
vector width. Single-option questions do not have a defined normalized entropy.

Probability inputs are sum-normalized without softmax. For raw logits, use
`src.metrics.logits_to_probs` first, or set `from_logits=True` in
`CorruptionRobustnessEvaluator`. Pass `choices_per_sample` for variable-option
batches; padding is removed before softmax. Inputs must contain valid option
distributions.

Dataset metrics use ordinary arithmetic means. For CSV summaries,
`python -m src.summary` accepts `--from_logits` for raw logit inputs. CSV rows
declare their actual option count in `QuestionType` (for example, `3-choice`).
Summary outputs record the input type and aggregation mode.

Responsiveness `kappa` uses the five corrupted predictions at levels 1-5,
excluding the clean prediction. Missing or duplicate severity files raise an
error. Option counts come from option metadata. Per-question responsiveness is
the mean over available corruption types.

<a id="4-analysis-and-visualization"></a>

## 📊 4. Analysis and Visualization

This section starts from evaluation outputs and produces robustness tables and
diagnostic views.

<a id="generate-corrupted-inputs"></a>

### 🖼️ Generate Corrupted Inputs

Corrupted images are not distributed as a separate payload because of their
size. Generate them from the clean Bench-C images:

```bash
python -m src.corruption.pipeline \
  --tsv data/bench_c/bench_c.tsv \
  --image-dir data/bench_c/bench_c_pictures/discriminative_bench \
  --output-root data/bench_c_corrupted \
  --levels 1 2 3 4 5 \
  --skip-existing
```

If `bench_c.tsv` contains embedded images, materialize them first:

```bash
python -m src.materialize_tsv_images \
  --tsv data/bench_c/bench_c.tsv \
  --output-dir data/bench_c/bench_c_pictures/discriminative_bench \
  --report-json results/materialized_images_report.json
```

Prepare corrupted evaluation TSVs:

```bash
python -m src.prepare_corrupted_tsv \
  --bench-tsv data/bench_c/bench_c.tsv \
  --corrupted-root data/bench_c_corrupted \
  --require-images \
  --report-json results/corrupted_tsv_report.json
```

<a id="robustness-tables"></a>

### 📋 Robustness Tables

Convert evaluation outputs to the prediction CSV format expected by
`src.summary`:

```bash
python -m src.prepare_prediction_csv \
  --eval-root results/evaluations/Qwen2.5-VL \
  --model Qwen2.5-VL \
  --bench-tsv data/bench_c/bench_c.tsv \
  --output-root results/model_predictions
```

Generate per-sample metrics and per-distortion summaries:

```bash
python -m src.summary \
  --root_dir results/model_predictions/Qwen2.5-VL \
  --out_dir results/robustness/Qwen2.5-VL
```

Aggregate one or more model summaries:

```bash
python -m src.metric_comparison \
  --summaries results/robustness/Qwen2.5-VL/summary_by_distortion.csv \
  --model-names Qwen2.5-VL \
  --output-dir results/metric_comparison
```

Main outputs:

| Output | Purpose |
|---|---|
| `combined_summary.csv` | Per-model, per-corruption, per-severity summary rows. |
| `metric_model_summary.csv` | Model-level averages for core metrics. |
| `severity_monotonicity.csv` | Severity trend summary. |
| `diagnostic_summary.md` | Compact Markdown report. |

Add confidence intervals and pairwise model tests when comparing models:

```bash
python -m src.statistical_significance \
  --input results/metric_comparison/combined_summary.csv \
  --output-dir results/statistical_significance
```

<a id="diagnostic-views"></a>

### 🔬 Diagnostic Views

`src.diagnostic_views` turns per-sample metric CSVs into grouped diagnostic
views and optional PDF plots:

```bash
python -m src.diagnostic_views \
  --per-sample results/robustness/Qwen2.5-VL/per_sample/gaussian_blur__sev1.csv \
               results/robustness/Qwen2.5-VL/per_sample/gaussian_blur__sev2.csv \
               results/robustness/Qwen2.5-VL/per_sample/gaussian_blur__sev3.csv \
               results/robustness/Qwen2.5-VL/per_sample/gaussian_blur__sev4.csv \
               results/robustness/Qwen2.5-VL/per_sample/gaussian_blur__sev5.csv \
  --output-dir results/diagnostic_views/Qwen2.5-VL \
  --plots
```

The command writes a combined per-sample file, view CSVs, a Markdown report,
metadata, and optional plots.

| View | Question Answered | CSV Output | Plot Output |
|---|---|---|---|
| Aggregate View | What is the overall response and structural shift? | `aggregate_view.csv` | `aggregate_ras_plot.pdf` |
| State View | Which clean-side state accounts for the shift? | `state_view.csv` | `state_ratio_plot.pdf` |
| Trajectory View | Is the change persistent, unstable, or recovered across severity? | `trajectory_view.csv` | `trajectory_composition_plot.pdf` |
| Component View | Does the shift come from uncertainty, calibration, or both? | `component_view.csv` | `component_plane_plot.pdf` |
| Severity View | How do clean-correct and clean-wrong effects change with severity? | `severity_view.csv` | `severity_ras_plot.pdf` |

Additional outputs:

| Output | Purpose |
|---|---|
| `combined_per_sample_metrics.csv` | Input rows merged across provided severities. |
| `diagnostic_views.md` | Compact diagnostic report. |
| `metadata.json` | Command metadata and generated view list. |

Example trajectory cases:

<p align="center">
  <img src="docs/assets/readme/trajectory_cases_main.png" width="780" alt="Representative trajectory cases across corruption severity">
</p>

<a id="selection-and-sensitivity-diagnostics"></a>

### 🎚️ Selection and Sensitivity Diagnostics

Use selector sensitivity analysis to inspect how stable the selected set is
under alternative selector weights, seeds, or leave-one-model settings:

```bash
python -m src.selection_sensitivity \
  --input results/selection/end_scores.csv \
  --output-dir results/selection_sensitivity \
  --sample-size 849
```

Use selection diagnostics to compare the candidate pool with the released
Bench-C split:

```bash
python -m src.selection_diagnostics \
  --candidate data/candidate_sets/candidate_sets.tsv \
  --selected data/bench_c/bench_c.tsv \
  --score-csv results/selection/end_scores.csv \
  --output-dir results/selection_diagnostics
```

Generate a coarse task-family view:

```bash
python -m src.task_family_diagnostics \
  --output-dir results/task_family_diagnostics
```


<a id="citation"></a>

## 📌 Citation

If you find Bench-C useful in your research, please cite:

```bibtex
@article{benchc2026,
  title={Diagnosing Corruption-Induced Reliability Failures in Vision-Language Models},
  author={Xiangjie Sui, Songyang Li, Hanwei Zhu, Baoliang Chen, Yuming Fang, and Xin Sun},
  journal={arXiv preprint arXiv:2511.19032},
  year={2026}
}
```

<a id="license"></a>

## 📄 License

MIT.
