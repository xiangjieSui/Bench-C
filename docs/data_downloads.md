# External Data Downloads

Bench-C TSV/image payloads and candidate-set TSV/image payloads are linked in
the main `README.md`.

## Corrupted Bench-C Images

Corrupted images are not distributed as a separate payload because the generated
image set is large. Generate them locally from the clean Bench-C images:

```bash
python -m src.corruption.pipeline \
  --tsv data/bench_c/bench_c.tsv \
  --image-dir data/bench_c/bench_c_pictures/discriminative_bench \
  --output-root data/bench_c_corrupted \
  --levels 1 2 3 4 5 \
  --skip-existing
```

The official single-corruption protocol uses the 19 corruptions listed in
`src/corruption/pipeline.py::ALL_DISTORTIONS` and severity levels 1-5.

Expected output structure:

```text
data/bench_c_corrupted/{distortion}/{severity}/{image_id}.jpg
```
