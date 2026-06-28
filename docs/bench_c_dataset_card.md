# Bench-C Dataset Card

## Scope

- Dataset: Bench-C
- Purpose: Diagnostic testbed for VLM visual-corruption robustness under a fixed MCQ protocol.
- Candidate pool: 4000 questions
- Official Bench-C split: 849 questions
- Official corruptions: 19 single corruptions
- Severity levels: 1, 2, 3, 4, 5

The official Bench-C testbed keeps the question set and the 19 single-corruption protocol fixed. Additional analyses should use the fixed split and protocol for comparability.

## Files

- Candidate TSV: `data/candidate_sets/candidate_sets.tsv`
- Bench-C TSV: `data/bench_c/bench_c.tsv`
- Image payload: see the Google Drive links in `README.md`

## TSV Fields

`index`, `question`, `hint`, `A`, `B`, `C`, `D`, `E`, `answer`, `category`, `image`, `l2-category`, `image_path`

## Official 19 Corruptions

`brightness`, `contrast`, `saturate`, `defocus_blur`, `gaussian_blur`, `glass_blur`, `motion_blur`, `zoom_blur`, `elastic_transform`, `gaussian_noise`, `impulse_noise`, `shot_noise`, `speckle_noise`, `fog`, `frost`, `snow`, `spatter`, `jpeg_compression`, `pixelate`

## Top Categories

| Category | Count | Ratio |
|---|---:|---:|
| biology & chemistry & physics | 42 | 4.95% |
| rotation | 35 | 4.12% |
| statistical reasoning | 32 | 3.77% |
| counting_by_category | 22 | 2.59% |
| geography & earth science & agriculture | 22 | 2.59% |
| spatial_relationship | 21 | 2.47% |
| structuralized_imagetext_understanding | 18 | 2.12% |
| face_retrieval | 18 | 2.12% |
| person_reid | 18 | 2.12% |
| image2image_retrieval | 17 | 2.00% |
| object_localization | 16 | 1.88% |
| numeric commonsense and calculation | 16 | 1.88% |

## Top L2 Categories

| L2 Category | Count | Ratio |
|---|---:|---:|
| web | 97 | 11.43% |
| image_retrieval | 92 | 10.84% |
| map | 85 | 10.01% |
| chart | 79 | 9.31% |
| science & technology | 75 | 8.83% |
| math | 63 | 7.42% |
| finegrained_perception (instance-level) | 43 | 5.06% |
| finegrained_perception (cross-instance) | 35 | 4.12% |
| logic_reasoning | 29 | 3.42% |
| counting | 29 | 3.42% |
| relation_reasoning | 27 | 3.18% |
| Spatial Understanding | 24 | 2.83% |