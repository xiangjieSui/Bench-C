"""Regression tests for the public evaluation protocol, without model inference."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.metrics import (
    compute_metric_suite, compute_metrics, entropy, logits_to_probs,
    normalize_probs, metric_mean, option_score_temperature,
)
from src.robustness import CorruptionRobustnessEvaluator
from src.summary import (
    build_probs_array_from_row, compute_dataset_metrics,
    compute_per_sample_metrics, parse_question_type, process_single_distortion,
)
from src.utils import compute_gini_scores_from_shards, save_gini_summary
from src.evaluate import _softmax_dict, VLLMBackend
from src.convert_existing_results import _softmax as convert_score_dict
from types import SimpleNamespace


@pytest.mark.parametrize("count,temperature", [(2, 0.5), (3, 0.3), (4, 0.3), (5, 0.3)])
def test_option_scores_share_temperature_across_interfaces(count, temperature):
    labels = list("ABCDE"[:count])
    scores = np.linspace(-1, 1, count)
    expected = np.exp((scores - scores.max()) / temperature)
    expected /= expected.sum()
    assert option_score_temperature(count) == temperature
    assert logits_to_probs(scores) == pytest.approx(expected)
    assert logits_to_probs(scores + 1000) == pytest.approx(expected)
    mapping = dict(zip(labels, scores))
    assert list(_softmax_dict(mapping).values()) == pytest.approx(expected)
    assert list(convert_score_dict({**mapping, "padding": 10000}, labels).values()) == pytest.approx(expected)
    row = pd.Series({**mapping, "padding": 10000})
    assert build_probs_array_from_row(row, count, from_logits=True) == pytest.approx(expected)
    assert evaluator([list(scores) + [10000]], [list(scores) + [-10000]], [count], logits=True).orig[0, :count] == pytest.approx(expected)


def test_vllm_scoring_uses_valid_option_count_and_preserves_image_input():
    calls = []
    top = [SimpleNamespace(token=" a", logprob=-1), SimpleNamespace(token="B", logprob=-2),
           SimpleNamespace(token="C", logprob=-0.1)]
    response = SimpleNamespace(choices=[SimpleNamespace(logprobs=SimpleNamespace(
        content=[SimpleNamespace(top_logprobs=top)]))])

    def create(**kwargs):
        calls.append(kwargs)
        return response

    backend = object.__new__(VLLMBackend)
    backend.model_path = "test-model"
    backend.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "test-image"}}]}]
    backend._build_messages = lambda *args: messages
    probs = backend.score_options("question", "image.jpg", ["A", "B"], {"A": "yes", "B": "no"})
    expected = logits_to_probs([-1, -2])
    assert list(probs) == ["A", "B"]
    assert list(probs.values()) == pytest.approx(expected)
    assert calls[0]["messages"] is messages
    assert calls[0]["temperature"] == 0
    assert calls[0]["max_tokens"] == 1


@pytest.mark.parametrize("count", [2, 3, 4, 5])
def test_probability_inputs_are_not_temperature_scaled(count):
    probs = np.arange(1, count + 1, dtype=float)
    probs /= probs.sum()
    row = pd.Series(dict(zip("ABCDE", probs)))
    assert build_probs_array_from_row(row, count) == pytest.approx(probs)
    assert evaluator([probs], [probs], [count]).orig[0] == pytest.approx(probs)


@pytest.mark.parametrize("count", [2, 3, 4, 5])
def test_entropy_uses_actual_option_count(count):
    p = np.full(count, 1 / count)
    assert entropy(p, count) == pytest.approx(1)
    clean = np.zeros(5)
    corrupt = np.zeros(5)
    clean[0], corrupt[:count] = 1, p
    result = compute_metrics(clean, corrupt, 0, num_options=count)
    assert result["dS"] == pytest.approx(1)
    assert result == pytest.approx(compute_metrics(clean[:count], p, 0))


def test_entropy_rejects_mismatched_denominator_and_single_option():
    with pytest.raises(ValueError):
        entropy(np.array([0.5, 0.5, 0, 0, 0]), 2)
    with pytest.raises(ValueError):
        compute_metrics([1], [1], 0)


@pytest.mark.parametrize("invalid", [[0, 0], [-1, 2], [np.nan, 1], [np.inf, 1], []])
def test_invalid_probabilities_are_not_silently_repaired(invalid):
    with pytest.raises(ValueError):
        normalize_probs(invalid)


def test_probability_and_logit_conversion_are_distinct():
    row = pd.Series({"A": 0.8, "B": 0.2, "C": 999})
    assert build_probs_array_from_row(row, 2) == pytest.approx([0.8, 0.2])
    assert build_probs_array_from_row(row, 2, from_logits=True) == pytest.approx(logits_to_probs([0.8, 0.2]))
    assert logits_to_probs([1000, 1000]) == pytest.approx([0.5, 0.5])
    assert logits_to_probs([0, -np.inf]) == pytest.approx([1, 0])
    assert np.isfinite(compute_metric_suite([1, 0], [0, 1], 0)["JS"])


def evaluator(clean, corrupt, counts, logits=False):
    return CorruptionRobustnessEvaluator(
        clean, np.zeros(len(clean), dtype=int), corrupt,
        np.zeros(len(clean), dtype=int), np.zeros(len(clean), dtype=int),
        from_logits=logits, choices_per_sample=counts,
    )


def test_evaluator_defaults_to_probabilities():
    ev = CorruptionRobustnessEvaluator([[0.8, 0.2]], [0], [[0.5, 0.5]], [0], [0])
    assert ev.orig[0] == pytest.approx([0.8, 0.2])
    assert ev.compute_dataset_level()["mean_dS"] == pytest.approx(1 - entropy([0.8, 0.2], 2))


def test_padding_is_removed_before_softmax():
    ev = evaluator([[0, 0, 10000]], [[2, 0, -10000]], [2], logits=True)
    assert ev.orig[0] == pytest.approx([0.5, 0.5, 0])
    assert ev.compute_per_sample()["dS"][0] == pytest.approx(entropy(logits_to_probs([2, 0]), 2) - 1)


def test_array_and_summary_aggregations_agree_and_default_to_mean():
    clean = np.array([[0.9, 0.1, 0], [0.6, 0.3, 0.1]])
    corrupt = np.array([[0.5, 0.5, 0], [0.2, 0.7, 0.1]])
    ev = evaluator(clean, corrupt, [2, 3])
    per, _ = compute_per_sample_metrics(clean, corrupt, [0, 0], [0, 1], [0, 0], [2, 3], [1, 9])
    default = compute_dataset_metrics(per)
    assert default["mean_RAS"] == pytest.approx(np.mean(per["RAS"]))
    assert compute_dataset_metrics(per, [1, 9])["mean_RAS"] == default["mean_RAS"]
    assert ev.compute_dataset_level() == pytest.approx({k: v for k, v in default.items() if k not in ("mean_C_O", "mean_C_O_deg")})
    assert ev.compute_dataset_level([1, 9])["mean_RAS"] == pytest.approx(default["mean_RAS"])
    with pytest.raises(ValueError):
        compute_dataset_metrics(per, aggregation="gini")
    with pytest.raises(ValueError):
        ev.compute_dataset_level([1, 9], aggregation="gini")
    assert metric_mean([0, np.nan, 1]) == pytest.approx(0.5)


@pytest.mark.parametrize("value", [None, "", "unknown", "6-choice"])
def test_missing_option_metadata_does_not_assume_five(value):
    with pytest.raises(ValueError):
        parse_question_type(value)


def write_shards(root, levels=range(6)):
    folder = root / "brightness"
    folder.mkdir()
    for level in levels:
        pd.DataFrame([{
            "image_path": "1.png", "prediction": "B" if level == 5 else "A",
            "A": "alpha", "B": "beta", "C": "gamma", "D": "delta",
        }]).to_excel(folder / f"model_brightness_{level}.xlsx", index=False)


def test_kappa_uses_levels_one_through_five(tmp_path):
    write_shards(tmp_path)
    result, types, ids = compute_gini_scores_from_shards(str(tmp_path))
    assert result["brightness"]["1"] == pytest.approx((1 - 0.8**2 - 0.2**2) / 0.75)
    assert types == ["brightness"] and ids == ["1"]


def test_missing_severity_does_not_substitute_clean(tmp_path):
    write_shards(tmp_path, range(5))
    with pytest.raises(ValueError, match="Missing severity"):
        compute_gini_scores_from_shards(str(tmp_path))


def test_kappa_does_not_infer_option_count_from_predictions(tmp_path):
    write_shards(tmp_path)
    for path in (tmp_path / "brightness").glob("*.xlsx"):
        frame = pd.read_excel(path).drop(columns=list("ABCD"))
        frame.to_excel(path, index=False)
    result, _, _ = compute_gini_scores_from_shards(str(tmp_path))
    assert result["brightness"] == {}


def test_kappa_missing_type_is_not_counted_as_zero(tmp_path):
    output = tmp_path / "summary.tsv"
    save_gini_summary({"blur": {"1": 0.4}, "noise": {}}, ["blur", "noise"], ["1"], str(output))
    row = pd.read_csv(output, sep="\t").iloc[0]
    assert row["Gini_score"] == pytest.approx(0.4)
    assert np.isnan(row["noise"])


@pytest.mark.parametrize("logits", [False, True])
def test_csv_pipeline_matches_direct_metrics(tmp_path, logits):
    folder = tmp_path / "brightness"
    folder.mkdir()
    clean, corrupt = [0.8, 0.2], [0.4, 0.6]
    for severity, values in [(0, clean), (1, corrupt)]:
        pd.DataFrame([{
            "Index": "1", "A": values[0], "B": values[1], "C": 0, "D": 0, "E": 0,
            "QuestionType": "2-choice", "GT": "A", "Pred": "A" if severity == 0 else "B",
        }]).to_csv(folder / f"model_brightness_{severity}.csv", index=False)
    result = process_single_distortion(folder, "brightness", {}, verbose=False, from_logits=logits)
    convert = logits_to_probs if logits else normalize_probs
    expected = compute_metrics(convert(clean), convert(corrupt), 0)
    assert result[1]["mean_RAS"] == pytest.approx(expected["RAS"])
