import csv
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_tsv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


class PublicReproducibilityTests(unittest.TestCase):
    def test_evaluate_treats_leading_slash_image_path_as_dataset_relative(self):
        from evaluate import BenchCEvaluator, ModelBackend

        class DummyBackend(ModelBackend):
            def predict(self, question, image_path, choices, options):
                return "A", 1.0

            def name(self):
                return "dummy"

        with tempfile.TemporaryDirectory() as tmp:
            image_dir = os.path.join(tmp, "gaussian_blur", "1")
            os.makedirs(image_dir)
            tsv = os.path.join(image_dir, "bench_c.tsv")
            image_path = os.path.join(image_dir, "1.jpg")
            with open(image_path, "wb") as f:
                f.write(b"not-used-by-dummy-backend")
            write_tsv(
                tsv,
                [{
                    "index": "1",
                    "question": "q1",
                    "hint": "",
                    "A": "yes",
                    "B": "no",
                    "C": "",
                    "D": "",
                    "E": "",
                    "answer": "A",
                    "category": "toy",
                    "image_path": "/1.jpg",
                }],
                ["index", "question", "hint", "A", "B", "C", "D", "E", "answer", "category", "image_path"],
            )

            evaluator = BenchCEvaluator(tsv, DummyBackend(), num_workers=1)

            self.assertEqual(evaluator.df.loc[0, "_resolved_image_path"], image_path)
            results, summary = evaluator.evaluate()
            self.assertEqual(summary.errors, 0)
            self.assertTrue(results[0].is_correct)

    def test_reproduce_bench_c_construction_matches_official_split(self):
        from reproduce_bench_c_construction import reconstruct_bench_c

        with tempfile.TemporaryDirectory() as tmp:
            candidate = os.path.join(tmp, "candidate.tsv")
            official = os.path.join(tmp, "bench_c.tsv")
            scores = os.path.join(tmp, "scores.csv")
            out = os.path.join(tmp, "rebuilt.tsv")
            report = os.path.join(tmp, "report.json")
            fields = ["index", "question", "answer", "category"]
            rows = [
                {"index": "1", "question": "q1", "answer": "A", "category": "ocr"},
                {"index": "2", "question": "q2", "answer": "B", "category": "map"},
                {"index": "3", "question": "q3", "answer": "C", "category": "chart"},
            ]
            write_tsv(candidate, rows, fields)
            write_tsv(official, [rows[2], rows[0]], fields)
            write_csv(
                scores,
                [
                    {"index": "1", "average_gini_score": "0.9", "is_selected": "1.0"},
                    {"index": "2", "average_gini_score": "0.2", "is_selected": "0.0"},
                    {"index": "3", "average_gini_score": "0.8", "is_selected": "1.0"},
                ],
                ["index", "average_gini_score", "is_selected"],
            )

            result = reconstruct_bench_c(
                candidate,
                out,
                selector_scores=scores,
                official_tsv=official,
                report_json=report,
            )

            self.assertEqual(result["status"], "matched_official_split")
            self.assertEqual(result["reconstructed_rows"], 2)
            self.assertTrue(result["row_order_matches_official"])
            with open(out, newline="", encoding="utf-8") as f:
                rebuilt = list(csv.DictReader(f, delimiter="\t"))
            self.assertEqual([row["index"] for row in rebuilt], ["3", "1"])
            self.assertTrue(os.path.exists(report))

    def test_prepare_selector_input_marks_existing_split_and_scores(self):
        from prepare_selector_input import prepare_selector_input

        with tempfile.TemporaryDirectory() as tmp:
            candidate = os.path.join(tmp, "candidate.tsv")
            selected = os.path.join(tmp, "selected.tsv")
            scores = os.path.join(tmp, "scores.csv")
            out = os.path.join(tmp, "end_scores.csv")
            report = os.path.join(tmp, "report.json")
            rows = [
                {"index": "1", "question": "q1", "answer": "A", "category": "ocr", "l2-category": "text"},
                {"index": "2", "question": "q2", "answer": "B", "category": "map", "l2-category": "map"},
            ]
            fields = ["index", "question", "answer", "category", "l2-category"]
            write_tsv(candidate, rows, fields)
            write_tsv(selected, rows[:1], fields)
            write_csv(
                scores,
                [
                    {"index": "1", "average_gini_score": "0.9", "sampled_val": "0.4"},
                    {"index": "2", "average_gini_score": "0.1", "sampled_val": "0.8"},
                ],
                ["index", "average_gini_score", "sampled_val"],
            )

            result = prepare_selector_input(candidate, selected, out, [scores], report)

            self.assertEqual(result["status"], "ready")
            self.assertEqual(result["marked_selected_rows"], 1)
            self.assertTrue(result["has_average_gini_score"])
            self.assertTrue(os.path.exists(out))

    def test_prepare_blackbox_pilot_samples_fixed_split(self):
        from prepare_blackbox_pilot import prepare_blackbox_pilot

        with tempfile.TemporaryDirectory() as tmp:
            bench = os.path.join(tmp, "bench.tsv")
            out = os.path.join(tmp, "pilot.tsv")
            report = os.path.join(tmp, "report.json")
            rows = [
                {"index": "1", "question": "q1", "answer": "A", "category": "ocr"},
                {"index": "2", "question": "q2", "answer": "B", "category": "map"},
                {"index": "3", "question": "q3", "answer": "C", "category": "ocr"},
            ]
            write_tsv(bench, rows, ["index", "question", "answer", "category"])

            result = prepare_blackbox_pilot(bench, out, size=2, seed=0, report_json=report)

            self.assertEqual(result["pilot_rows"], 2)
            self.assertEqual(result["official_bench_c_rows"], 3)
            self.assertTrue(os.path.exists(out))
            self.assertTrue(os.path.exists(report))

    def test_evaluate_scores_options_for_multiple_open_model_backends(self):
        from evaluate import BenchCEvaluator, ModelBackend

        class ScoringBackend(ModelBackend):
            def __init__(self, model_name, scores):
                self.model_name = model_name
                self.scores = scores

            def predict(self, question, image_path, choices, options):
                return "A", 1.0

            def score_options(self, question, image_path, choices, options):
                total = sum(self.scores[c] for c in choices)
                return {c: self.scores[c] / total for c in choices}

            def name(self):
                return self.model_name

        model_scores = {
            "Qwen2.5-VL-7B-Instruct": {"A": 0.70, "B": 0.20, "C": 0.10},
            "InternVL3-8B": {"A": 0.15, "B": 0.75, "C": 0.10},
            "LLaVA-1.6-7B": {"A": 0.05, "B": 0.15, "C": 0.80},
        }

        with tempfile.TemporaryDirectory() as tmp:
            image_path = os.path.join(tmp, "1.jpg")
            with open(image_path, "wb") as f:
                f.write(b"not-used-by-dummy-backend")
            tsv = os.path.join(tmp, "bench.tsv")
            write_tsv(
                tsv,
                [{
                    "index": "1",
                    "question": "q1",
                    "hint": "",
                    "A": "alpha",
                    "B": "beta",
                    "C": "gamma",
                    "D": "",
                    "E": "",
                    "answer": "A",
                    "category": "toy",
                    "image_path": "1.jpg",
                }],
                ["index", "question", "hint", "A", "B", "C", "D", "E", "answer", "category", "image_path"],
            )

            for model_name, scores in model_scores.items():
                evaluator = BenchCEvaluator(
                    tsv,
                    ScoringBackend(model_name, scores),
                    image_root=tmp,
                    num_workers=1,
                    distribution_mode="auto",
                )
                results, summary = evaluator.evaluate()
                result = results[0]
                expected = max(scores, key=scores.get)
                self.assertEqual(summary.errors, 0, model_name)
                self.assertEqual(result.pred_label, expected, model_name)
                self.assertEqual(result.distribution_source, "logits")
                self.assertEqual(result.sample_count, 1)
                self.assertIsNone(result.sampling_temperature)
                self.assertAlmostEqual(sum(result.option_distribution.values()), 1.0)
                self.assertAlmostEqual(result.confidence, result.option_distribution[expected])

    def test_evaluate_uses_sampling_only_when_option_scores_are_unavailable(self):
        from evaluate import BenchCEvaluator, ModelBackend

        class SamplingFallbackBackend(ModelBackend):
            def __init__(self):
                self.calls = 0

            def predict(self, question, image_path, choices, options):
                self.calls += 1
                return "B" if self.calls <= 3 else "A", 1.0

            def score_options(self, question, image_path, choices, options):
                raise NotImplementedError("scores unavailable")

            def name(self):
                return "open-model-without-option-scores"

        with tempfile.TemporaryDirectory() as tmp:
            image_path = os.path.join(tmp, "1.jpg")
            with open(image_path, "wb") as f:
                f.write(b"not-used-by-dummy-backend")
            tsv = os.path.join(tmp, "bench.tsv")
            write_tsv(
                tsv,
                [{
                    "index": "1",
                    "question": "q1",
                    "hint": "",
                    "A": "alpha",
                    "B": "beta",
                    "C": "",
                    "D": "",
                    "E": "",
                    "answer": "B",
                    "category": "toy",
                    "image_path": "1.jpg",
                }],
                ["index", "question", "hint", "A", "B", "C", "D", "E", "answer", "category", "image_path"],
            )

            evaluator = BenchCEvaluator(
                tsv,
                SamplingFallbackBackend(),
                image_root=tmp,
                num_workers=1,
                distribution_mode="auto",
                sample_count=4,
                sampling_temperature=0.8,
            )
            results, summary = evaluator.evaluate()
            result = results[0]

            self.assertEqual(summary.errors, 0)
            self.assertEqual(result.pred_label, "B")
            self.assertEqual(result.distribution_source, "sampling")
            self.assertEqual(result.sample_count, 4)
            self.assertEqual(result.sampling_temperature, 0.8)
            self.assertAlmostEqual(result.option_distribution["B"], 0.75)

    def test_corruption_pipeline_skip_existing_outputs(self):
        import numpy as np
        from PIL import Image
        from corruption.pipeline import GaussianBlurProcessor, process_distortion_level

        with tempfile.TemporaryDirectory() as tmp:
            image_dir = os.path.join(tmp, "images")
            output_root = os.path.join(tmp, "corrupted")
            os.makedirs(image_dir)
            Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(os.path.join(image_dir, "1.jpg"))
            output_dir = os.path.join(output_root, "gaussian_blur", "1")
            os.makedirs(output_dir)
            existing = os.path.join(output_dir, "1.jpg")
            Image.fromarray(np.ones((8, 8, 3), dtype=np.uint8)).save(existing)

            result = process_distortion_level(
                image_dir=image_dir,
                output_root=output_root,
                distortion="gaussian_blur",
                level=1,
                processor_class=GaussianBlurProcessor,
                skip_existing=True,
            )

            self.assertEqual(result["skipped_existing"], 1)
            self.assertEqual(result["success"], 0)

    def test_diagnostic_views_generate_paper_aligned_outputs(self):
        from diagnostic_views import run_diagnostic_views

        with tempfile.TemporaryDirectory() as tmp:
            per_sample = os.path.join(tmp, "per_sample.csv")
            rows = []
            for model in ["M1", "M2"]:
                for idx in ["q1", "q2", "q3", "q4"]:
                    for severity in range(1, 6):
                        if idx == "q1":
                            state = "cc"
                        elif idx == "q2":
                            state = "cw" if severity >= 3 else "cc"
                        elif idx == "q3":
                            state = "wc" if severity >= 4 else "ww"
                        else:
                            state = "ww"
                        rows.append({
                            "index": idx,
                            "model": model,
                            "distortion": "blur",
                            "severity": severity,
                            "state": state,
                            "RAS": -0.05 * severity if state[0] == "c" else 0.02 * severity,
                            "dS": 0.01 * severity,
                            "dC": -0.01 * severity if state in {"cc", "wc"} else 0.02 * severity,
                            "dAcc": -1 if state == "cw" else (1 if state == "wc" else 0),
                            "top1_consistency": 1 if state in {"cc", "ww"} else 0,
                            "gini": 1.0,
                        })
            write_csv(
                per_sample,
                rows,
                [
                    "index", "model", "distortion", "severity", "state", "RAS",
                    "dS", "dC", "dAcc", "top1_consistency", "gini",
                ],
            )

            output_dir = os.path.join(tmp, "views")
            result = run_diagnostic_views([per_sample], output_dir, make_plots=True)

            for key in [
                "aggregate_view",
                "state_view",
                "component_view",
                "trajectory_view",
                "severity_view",
                "aggregate_ras_plot",
                "state_ratio_plot",
                "component_plane_plot",
                "trajectory_composition_plot",
                "severity_ras_plot",
            ]:
                self.assertTrue(os.path.exists(result[key]), key)

            with open(result["trajectory_view"], newline="", encoding="utf-8") as f:
                trajectories = list(csv.DictReader(f))
            classes = {row["trajectory_class"] for row in trajectories}
            self.assertIn("always_correct", classes)
            self.assertIn("reversible_collapse", classes)
            self.assertIn("unstable_recovery", classes)


if __name__ == "__main__":
    unittest.main()
