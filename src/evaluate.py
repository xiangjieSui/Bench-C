"""
Bench-C evaluation interface for VLMs.

Supports both local model calls (vLLM, HuggingFace) and remote API calls
(OpenAI-compatible, Claude, etc.) with unified output and result summarization.

Example:
    # Local evaluation with vLLM
    python -m src.evaluate \\
        --tsv data/bench_c/bench_c.tsv \\
        --mode local \\
        --backend vllm \\
        --model_path Qwen/Qwen2-VL-7B-Instruct \\
        --output results/qwen7b.json

    # API evaluation with OpenAI-compatible endpoint
    python -m src.evaluate \\
        --tsv data/bench_c/bench_c.tsv \\
        --mode api \\
        --api_base https://api.openai.com/v1 \\
        --api_key $OPENAI_API_KEY \\
        --model gpt-4o \\
        --output results/gpt4o.json

    # Batch evaluation on corrupted Bench-C. Prepare this TSV with
    # src.prepare_corrupted_tsv so image_path points to corrupted images.
    python -m src.evaluate \\
        --tsv data/bench_c_corrupted/gaussian_noise/1/bench_c.tsv \\
        --mode api \\
        --api_base http://localhost:8000/v1 \\
        --model my-model \\
        --output results/corrupted/gaussian_noise_1.json
"""

import os
import re
import json
import base64
import argparse
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Literal
from dataclasses import dataclass, field, asdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from abc import ABC, abstractmethod

import pandas as pd
import numpy as np
from tqdm import tqdm

try:
    from .utils import LETTER_TO_IDX
except ImportError:  # pragma: no cover - supports direct script execution
    from utils import LETTER_TO_IDX


# ---------------------------------------------------------------------------
# Model Backend Protocols
# ---------------------------------------------------------------------------

class OptionScoringUnavailable(RuntimeError):
    """Raised when a backend cannot expose option-level scores."""


class ModelBackend(ABC):
    """Abstract base class for model inference backends."""

    @abstractmethod
    def predict(
        self,
        question: str,
        image_path: str,
        choices: List[str],
        options: Dict[str, str],
    ) -> Tuple[str, float]:
        """
        Run a single prediction.

        Args:
            question: Question text.
            image_path: Path to image file.
            choices: List of choice labels (e.g. ['A', 'B', 'C', 'D']).
            options: Dict mapping choice labels to option texts.

        Returns:
            Tuple of (predicted_label, confidence).
        """
        pass

    @abstractmethod
    def name(self) -> str:
        """Return backend identifier string."""
        pass

    def score_options(
        self,
        question: str,
        image_path: str,
        choices: List[str],
        options: Dict[str, str],
    ) -> Dict[str, float]:
        """Return option probabilities when the backend exposes model scores."""
        raise OptionScoringUnavailable(f"{self.name()} does not support option scoring")


def _softmax_dict(scores: Dict[str, float]) -> Dict[str, float]:
    if not scores:
        return {}
    keys = list(scores)
    vals = np.array([scores[k] for k in keys], dtype=float)
    vals = vals - np.max(vals)
    probs = np.exp(vals)
    total = probs.sum()
    if not np.isfinite(total) or total <= 0:
        return {k: 1.0 / len(keys) for k in keys}
    probs = probs / total
    return {k: float(v) for k, v in zip(keys, probs)}


# ---------------------------------------------------------------------------
# Local Backends
# ---------------------------------------------------------------------------

class VLLMBackend(ModelBackend):
    """
    vLLM backend for local inference.

    Uses the vLLM OpenAI-compatible server or direct pipeline inference.
    """

    def __init__(
        self,
        model_path: str,
        api_base: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        max_tokens: int = 512,
        image_field: str = "image",
    ):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package required for vLLM backend: pip install openai")

        self.client = OpenAI(api_key=api_key, base_url=api_base)
        self.model_path = model_path
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.image_field = image_field

    def name(self) -> str:
        return f"vLLM/{self.model_path}"

    def _build_messages(
        self,
        question: str,
        image_path: str,
        choices: List[str],
        options: Dict[str, str],
    ) -> List[Dict]:
        """Build multi-modal message payload."""
        # Encode image as base64
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("utf-8")

        content = [
            {"type": "text", "text": question},
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{img_b64}"
                },
            },
        ]

        # Add choices if available
        if choices and options:
            choices_text = "\n".join(f"{c}. {options.get(c, '')}" for c in choices if options.get(c))
            content[0]["text"] = f"{question}\n\n{choices_text}"

        return [
            {"role": "user", "content": content}
        ]

    def predict(
        self,
        question: str,
        image_path: str,
        choices: List[str],
        options: Dict[str, str],
    ) -> Tuple[str, float]:
        messages = self._build_messages(question, image_path, choices, options)

        response = self.client.chat.completions.create(
            model=self.model_path,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        answer_text = response.choices[0].message.content.strip()

        # Parse answer
        pred_label = self._parse_answer(answer_text, choices)
        confidence = 1.0  # vLLM doesn't provide confidences in chat mode

        return pred_label, confidence

    def score_options(
        self,
        question: str,
        image_path: str,
        choices: List[str],
        options: Dict[str, str],
    ) -> Dict[str, float]:
        messages = self._build_messages(question, image_path, choices, options)
        response = self.client.chat.completions.create(
            model=self.model_path,
            messages=messages,
            temperature=0.0,
            max_tokens=1,
            logprobs=True,
            top_logprobs=20,
        )

        choice = response.choices[0]
        logprobs = getattr(choice, "logprobs", None)
        content = getattr(logprobs, "content", None) if logprobs is not None else None
        if not content:
            raise OptionScoringUnavailable("vLLM response does not contain token logprobs")

        top = getattr(content[0], "top_logprobs", None) or []
        token_scores: Dict[str, float] = {}
        for item in top:
            token = str(getattr(item, "token", "")).strip().upper()
            value = float(getattr(item, "logprob"))
            for c in choices:
                if token == c.upper():
                    token_scores[c] = max(token_scores.get(c, -np.inf), value)

        if not token_scores:
            raise OptionScoringUnavailable("No valid option token was found in vLLM logprobs")
        return _softmax_dict({c: token_scores.get(c, -np.inf) for c in choices})

    def _parse_answer(self, text: str, choices: List[str]) -> str:
        text = text.strip().upper()
        # Try to find choice letter first
        for c in choices:
            if text.startswith(c.upper()) or re.match(rf"^{re.escape(c.upper())}[\.\)]", text):
                return c
        # Fallback: find any choice letter in response
        for c in choices:
            if c.upper() in text:
                return c
        return choices[0] if choices else ""


class HuggingFaceBackend(ModelBackend):
    """
    HuggingFace Transformers + PIL backend for local inference.

    Supports models like Qwen2-VL, LLaVA, etc.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        temperature: float = 0.0,
        max_new_tokens: int = 512,
        max_tokens: Optional[int] = None,
    ):
        self.model_path = model_path
        self.device = device
        self.temperature = temperature
        self.max_new_tokens = max_tokens if max_tokens is not None else max_new_tokens
        self._pipeline = None

    def name(self) -> str:
        return f"HF/{self.model_path}"

    def _load_pipeline(self):
        if self._pipeline is not None:
            return

        from transformers import pipeline

        # Try Qwen2-VL first
        try:
            from transformers import Qwen2VLForConditionalGeneration
            from qwen_vl_utils import process_vision_info
            self._pipeline = ("qwen2vl", None)
            return
        except ImportError:
            pass

        # Fallback: generic vision-language pipeline
        self._pipeline = ("generic", pipeline(
            "image-to-text",
            model=self.model_path,
            device=self.device,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ))

    def predict(
        self,
        question: str,
        image_path: str,
        choices: List[str],
        options: Dict[str, str],
    ) -> Tuple[str, float]:
        self._load_pipeline()

        if self._pipeline[0] == "qwen2vl":
            return self._predict_qwen2vl(question, image_path, choices, options)
        else:
            return self._predict_generic(question, image_path, choices, options)

    def _predict_qwen2vl(
        self,
        question: str,
        image_path: str,
        choices: List[str],
        options: Dict[str, str],
    ) -> Tuple[str, float]:
        from transformers import Qwen2VLForConditionalGeneration
        from qwen_vl_utils import process_vision_info
        import torch

        if not hasattr(self, "_qwen_model"):
            from transformers import AutoProcessor
            self._qwen_model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_path,
                torch_dtype=torch.float16,
                device_map=self.device,
            )
            self._qwen_processor = AutoProcessor.from_pretrained(self.model_path)

        choices_text = "\n".join(f"{c}. {options.get(c, '')}" for c in choices if options.get(c))
        prompt = f"{question}\n\n{choices_text}"

        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": prompt},
            ]}
        ]

        text = self._qwen_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self._qwen_processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self._qwen_model.device) for k, v in inputs.items()}

        with torch.no_grad():
            output_ids = self._qwen_model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature if self.temperature > 0 else None,
                do_sample=self.temperature > 0,
            )

        generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
        answer_text = self._qwen_processor.batch_decode(
            generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )[0].strip()

        pred_label = self._parse_answer(answer_text, choices)
        return pred_label, 1.0

    def score_options(
        self,
        question: str,
        image_path: str,
        choices: List[str],
        options: Dict[str, str],
    ) -> Dict[str, float]:
        self._load_pipeline()
        if self._pipeline[0] != "qwen2vl":
            raise OptionScoringUnavailable("Option scoring is implemented for Qwen2-VL style HF models")
        return self._score_options_qwen2vl(question, image_path, choices, options)

    def _score_options_qwen2vl(
        self,
        question: str,
        image_path: str,
        choices: List[str],
        options: Dict[str, str],
    ) -> Dict[str, float]:
        from transformers import Qwen2VLForConditionalGeneration
        from qwen_vl_utils import process_vision_info
        import torch
        import torch.nn.functional as F

        if not choices:
            return {}

        if not hasattr(self, "_qwen_model"):
            from transformers import AutoProcessor
            self._qwen_model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_path,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map=self.device,
            )
            self._qwen_processor = AutoProcessor.from_pretrained(self.model_path)

        choices_text = "\n".join(f"{c}. {options.get(c, '')}" for c in choices if options.get(c))
        prompt = f"{question}\n\n{choices_text}"
        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": prompt},
            ]}
        ]
        base_text = self._qwen_processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        image_inputs, video_inputs = process_vision_info(messages)

        prompt_inputs = self._qwen_processor(
            text=[base_text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        prompt_len = int(prompt_inputs.input_ids.shape[1])

        scores: Dict[str, float] = {}
        for choice in choices:
            full_inputs = self._qwen_processor(
                text=[base_text + choice],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            full_inputs = {k: v.to(self._qwen_model.device) for k, v in full_inputs.items()}
            labels = full_inputs["input_ids"].clone()
            labels[:, :prompt_len] = -100

            with torch.no_grad():
                outputs = self._qwen_model(**full_inputs)

            shift_logits = outputs.logits[:, :-1, :]
            shift_labels = labels[:, 1:]
            valid = shift_labels.ne(-100)
            if not valid.any():
                scores[choice] = -np.inf
                continue

            log_probs = F.log_softmax(shift_logits, dim=-1)
            token_log_probs = log_probs.gather(
                -1,
                shift_labels.clamp_min(0).unsqueeze(-1),
            ).squeeze(-1)
            scores[choice] = float(token_log_probs[valid].sum().item())

        return _softmax_dict(scores)

    def _predict_generic(
        self,
        question: str,
        image_path: str,
        choices: List[str],
        options: Dict[str, str],
    ) -> Tuple[str, float]:
        pipe = self._pipeline[1]
        choices_text = "\n".join(f"{c}. {options.get(c, '')}" for c in choices if options.get(c))
        prompt = f"{question}\n\n{choices_text}"

        result = pipe(
            image_path,
            prompt,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            do_sample=self.temperature > 0,
        )
        answer_text = result[0]["generated_text"].strip()
        pred_label = self._parse_answer(answer_text, choices)
        return pred_label, 1.0

    def _parse_answer(self, text: str, choices: List[str]) -> str:
        text = text.strip().upper()
        for c in choices:
            if text.startswith(c.upper()) or re.match(rf"^{re.escape(c.upper())}[\.\)]", text):
                return c
        for c in choices:
            if c.upper() in text:
                return c
        return choices[0] if choices else ""


# ---------------------------------------------------------------------------
# API Backends
# ---------------------------------------------------------------------------

class OpenAIAPIBackend(ModelBackend):
    """OpenAI-compatible API backend (works with any OpenAI-compatible server)."""

    def __init__(
        self,
        model: str,
        api_base: str = "https://api.openai.com/v1",
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package required: pip install openai")

        self.client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"), base_url=api_base)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def name(self) -> str:
        return f"OpenAI/{self.model}"

    def predict(
        self,
        question: str,
        image_path: str,
        choices: List[str],
        options: Dict[str, str],
    ) -> Tuple[str, float]:
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("utf-8")

        choices_text = "\n".join(f"{c}. {options.get(c, '')}" for c in choices if options.get(c))
        prompt = f"{question}\n\n{choices_text}"

        content = [
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
            },
        ]

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": content}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            answer_text = response.choices[0].message.content.strip()
        except Exception as e:
            # Fallback: text-only prompt
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            answer_text = response.choices[0].message.content.strip()

        pred_label = self._parse_answer(answer_text, choices)
        return pred_label, 1.0

    def _parse_answer(self, text: str, choices: List[str]) -> str:
        text = text.strip().upper()
        for c in choices:
            if text.startswith(c.upper()) or re.match(rf"^{re.escape(c.upper())}[\.\)]", text):
                return c
        for c in choices:
            if c.upper() in text:
                return c
        return choices[0] if choices else ""


class ClaudeAPIBackend(ModelBackend):
    """Anthropic Claude API backend."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ):
        try:
            from anthropic import Anthropic
        except ImportError:
            raise ImportError("anthropic package required: pip install anthropic")

        self.client = Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def name(self) -> str:
        return f"Claude/{self.model}"

    def predict(
        self,
        question: str,
        image_path: str,
        choices: List[str],
        options: Dict[str, str],
    ) -> Tuple[str, float]:
        with open(image_path, "rb") as f:
            img_bytes = f.read()

        choices_text = "\n".join(f"{c}. {options.get(c, '')}" for c in choices if options.get(c))
        prompt = f"{question}\n\n{choices_text}"

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                    "data": base64.b64encode(img_bytes).decode("utf-8"),
                                },
                            },
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
            )
            answer_text = response.content[0].text.strip()
        except Exception:
            # Fallback: text-only
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            answer_text = response.content[0].text.strip()

        pred_label = self._parse_answer(answer_text, choices)
        return pred_label, 1.0

    def _parse_answer(self, text: str, choices: List[str]) -> str:
        text = text.strip().upper()
        for c in choices:
            if text.startswith(c.upper()) or re.match(rf"^{re.escape(c.upper())}[\.\)]", text):
                return c
        for c in choices:
            if c.upper() in text:
                return c
        return choices[0] if choices else ""


# ---------------------------------------------------------------------------
# Backend Factory
# ---------------------------------------------------------------------------

def create_backend(
    mode: Literal["local", "api"],
    backend: str,
    **kwargs,
) -> ModelBackend:
    """
    Create a model inference backend.

    Args:
        mode: 'local' or 'api'
        backend: Backend name ('vllm', 'hf', 'openai', 'claude')
        **kwargs: Backend-specific configuration

    Returns:
        ModelBackend instance
    """
    if mode == "api":
        if backend == "openai":
            return OpenAIAPIBackend(**kwargs)
        elif backend == "claude":
            return ClaudeAPIBackend(**kwargs)
        else:
            raise ValueError(f"Unknown API backend: {backend}")
    elif mode == "local":
        if backend == "vllm":
            return VLLMBackend(**kwargs)
        elif backend == "hf":
            return HuggingFaceBackend(**kwargs)
        else:
            raise ValueError(f"Unknown local backend: {backend}")
    else:
        raise ValueError(f"Unknown mode: {mode}")


# ---------------------------------------------------------------------------
# Bench-C Evaluator
# ---------------------------------------------------------------------------

@dataclass
class EvalResult:
    """Single sample evaluation result."""
    index: str
    question: str
    choices: List[str]
    options: Dict[str, str]
    gt_label: str
    pred_label: str
    confidence: float
    is_correct: bool
    latency_ms: float
    option_distribution: Dict[str, float] = field(default_factory=dict)
    distribution_source: str = ""
    sample_count: int = 1
    sampling_temperature: Optional[float] = None
    error: Optional[str] = None


@dataclass
class EvalSummary:
    """Evaluation summary statistics."""
    model_name: str
    backend: str
    total_samples: int
    correct_count: int
    accuracy: float
    per_category: Dict[str, float] = field(default_factory=dict)
    per_distortion: Dict[str, float] = field(default_factory=dict)
    latency_avg_ms: float = 0.0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    errors: int = 0


class BenchCEvaluator:
    """
    Evaluate VLMs on Bench-C (clean or corrupted).

    Supports TSV files with columns: index, question, hint, A, B, C, D, E,
    answer, category, image, l2-category, image_path

    Image path can be:
      - Absolute path to image file
      - Relative path (joined with --image-root)
      - List format like "['/5.jpg']" (relative by default)
    """

    def __init__(
        self,
        tsv_path: str,
        backend: ModelBackend,
        image_root: Optional[str] = None,
        choices: Tuple[str, ...] = ("A", "B", "C", "D", "E"),
        max_samples: Optional[int] = None,
        num_workers: int = 8,
        distribution_mode: str = "none",
        sample_count: int = 32,
        sampling_temperature: float = 0.7,
    ):
        self.tsv_path = tsv_path
        self.backend = backend
        self.image_root = image_root or self._detect_image_root(tsv_path)
        self.choices = list(choices)
        self.max_samples = max_samples
        self.num_workers = num_workers
        self.distribution_mode = distribution_mode
        self.sample_count = max(1, int(sample_count))
        self.sampling_temperature = float(sampling_temperature)

        self.df = self._load_tsv()

    def _detect_image_root(self, tsv_path: str) -> str:
        """Detect image root from TSV location.

        Corrupted evaluation TSVs live next to their corrupted images:
        data/bench_c_corrupted/{distortion}/{severity}/bench_c.tsv.
        For those files, the TSV directory itself is the image root.
        """
        tsv_dir = Path(tsv_path).parent
        # Try common locations
        for candidate in [
            tsv_dir / "bench_c_pictures",
            tsv_dir.parent / "bench_c_pictures",
            tsv_dir,
        ]:
            if candidate.exists():
                return str(candidate)
        return str(tsv_dir)

    def _load_tsv(self) -> pd.DataFrame:
        """Load and parse TSV file."""
        df = pd.read_csv(self.tsv_path, sep="\t", dtype=str, keep_default_na=False)

        # Parse image_path (may be list format like "['/5.jpg']")
        def parse_image_path(path_str: str) -> str:
            path_str = str(path_str).strip()
            # Handle list format
            if path_str.startswith("["):
                try:
                    paths = json.loads(path_str.replace("'", '"'))
                    if paths:
                        path_str = paths[0]
                except (json.JSONDecodeError, ValueError):
                    pass
            # Remove brackets if still present
            path_str = path_str.strip("[]'\"")

            # Bench-C TSVs often store dataset-relative paths with a leading
            # slash, e.g. "/123.jpg". Treat those as relative unless the
            # absolute filesystem path really exists.
            if os.path.isabs(path_str) and os.path.exists(path_str):
                return path_str
            return os.path.join(self.image_root, path_str.lstrip("/"))

        df["_resolved_image_path"] = df["image_path"].apply(parse_image_path)

        # Normalize answer
        df["_gt_label"] = df["answer"].str.strip().str.upper()

        # Filter columns
        self.col_question = "question"
        self.col_hint = "hint"
        self.col_category = "category"

        return df

    def _build_question(
        self,
        row: pd.Series,
        include_hint: bool = True,
    ) -> str:
        """Build full question text from row."""
        parts = []
        if include_hint and row.get(self.col_hint):
            parts.append(str(row[self.col_hint]))
        parts.append(str(row[self.col_question]))
        return "\n".join(parts)

    def _get_choices_and_options(self, row: pd.Series) -> Tuple[List[str], Dict[str, str]]:
        """Extract choice labels and option texts from row."""
        choices = []
        options = {}
        for c in self.choices:
            val = row.get(c, "")
            if str(val).strip():
                choices.append(c)
                options[c] = str(val).strip()
        return choices, options

    def _eval_single(self, row: pd.Series) -> EvalResult:
        """Evaluate a single sample."""
        idx = str(row.get("index", "")).strip()
        question = self._build_question(row)
        img_path = row["_resolved_image_path"]
        gt_label = row["_gt_label"]
        choices, options = self._get_choices_and_options(row)

        start = time.time()
        error = None
        pred_label = ""
        confidence = 0.0
        option_distribution: Dict[str, float] = {}
        distribution_source = ""
        actual_sample_count = 1

        try:
            if not os.path.exists(img_path):
                error = f"Image not found: {img_path}"
            elif self.distribution_mode in {"logits", "auto"}:
                try:
                    option_distribution = self.backend.score_options(
                        question=question,
                        image_path=img_path,
                        choices=choices,
                        options=options,
                    )
                    if option_distribution:
                        pred_label = max(option_distribution, key=option_distribution.get)
                        confidence = float(option_distribution[pred_label])
                        distribution_source = "logits"
                    else:
                        pred_label, confidence = self.backend.predict(
                            question=question,
                            image_path=img_path,
                            choices=choices,
                            options=options,
                        )
                except (OptionScoringUnavailable, NotImplementedError):
                    if self.distribution_mode != "auto":
                        raise
                    option_distribution = self._estimate_option_distribution(
                        question=question,
                        image_path=img_path,
                        choices=choices,
                        options=options,
                    )
                    if option_distribution:
                        pred_label = max(option_distribution, key=option_distribution.get)
                        confidence = float(option_distribution[pred_label])
                        distribution_source = "sampling"
                        actual_sample_count = self.sample_count
                    else:
                        pred_label, confidence = self.backend.predict(
                            question=question,
                            image_path=img_path,
                            choices=choices,
                            options=options,
                        )
            elif self.distribution_mode == "sampling":
                option_distribution = self._estimate_option_distribution(
                    question=question,
                    image_path=img_path,
                    choices=choices,
                    options=options,
                )
                if option_distribution:
                    pred_label = max(option_distribution, key=option_distribution.get)
                    confidence = float(option_distribution[pred_label])
                    distribution_source = "sampling"
                    actual_sample_count = self.sample_count
                else:
                    pred_label, confidence = self.backend.predict(
                        question=question,
                        image_path=img_path,
                        choices=choices,
                        options=options,
                    )
            else:
                pred_label, confidence = self.backend.predict(
                    question=question,
                    image_path=img_path,
                    choices=choices,
                    options=options,
                )
        except Exception as e:
            error = str(e)

        latency_ms = (time.time() - start) * 1000
        is_correct = (pred_label == gt_label) if not error else False

        return EvalResult(
            index=idx,
            question=question,
            choices=choices,
            options=options,
            gt_label=gt_label,
            pred_label=pred_label,
            confidence=confidence,
            option_distribution=option_distribution,
            distribution_source=distribution_source,
            sample_count=actual_sample_count,
            sampling_temperature=self.sampling_temperature if distribution_source == "sampling" else None,
            is_correct=is_correct,
            latency_ms=latency_ms,
            error=error,
        )

    def _estimate_option_distribution(
        self,
        question: str,
        image_path: str,
        choices: List[str],
        options: Dict[str, str],
    ) -> Dict[str, float]:
        """
        Estimate a black-box option distribution via repeated stochastic decoding.

        If the backend exposes a mutable temperature attribute, it is temporarily
        set to ``sampling_temperature`` for the sampling calls.
        """
        if not choices:
            return {}

        old_temperature = getattr(self.backend, "temperature", None)
        if old_temperature is not None:
            setattr(self.backend, "temperature", self.sampling_temperature)

        counts = {c: 0 for c in choices}
        try:
            for _ in range(self.sample_count):
                pred, _conf = self.backend.predict(
                    question=question,
                    image_path=image_path,
                    choices=choices,
                    options=options,
                )
                pred = str(pred).strip().upper()
                if pred in counts:
                    counts[pred] += 1
        finally:
            if old_temperature is not None:
                setattr(self.backend, "temperature", old_temperature)

        total = sum(counts.values())
        if total == 0:
            return {c: 1.0 / len(choices) for c in choices}
        return {c: counts[c] / float(total) for c in choices}

    def evaluate(self) -> Tuple[List[EvalResult], EvalSummary]:
        """
        Run evaluation on all samples.

        Returns:
            Tuple of (per_sample_results, summary)
        """
        rows = self.df.to_dict("records")
        if self.max_samples:
            rows = rows[: self.max_samples]

        results: List[EvalResult] = []
        errors = 0

        if self.num_workers == 1:
            for row in tqdm(rows, desc=f"Evaluating ({self.backend.name()})"):
                results.append(self._eval_single(row))
                if results[-1].error:
                    errors += 1
        else:
            with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
                futures = {executor.submit(self._eval_single, row): row for row in rows}
                for future in tqdm(as_completed(futures), total=len(futures), desc=f"Evaluating ({self.backend.name()})"):
                    result = future.result()
                    results.append(result)
                    if result.error:
                        errors += 1

        # Sort by index
        results.sort(key=lambda r: r.index)

        # Compute summary
        summary = self._summarize(results, errors)

        return results, summary

    def _summarize(self, results: List[EvalResult], errors: int) -> EvalSummary:
        """Compute summary statistics."""
        correct = sum(1 for r in results if r.is_correct)
        total = len(results)

        latencies = [r.latency_ms for r in results if not r.error]
        latencies.sort()

        summary = EvalSummary(
            model_name=self.backend.name(),
            backend=self.backend.name(),
            total_samples=total,
            correct_count=correct,
            accuracy=correct / total if total > 0 else 0.0,
            latency_avg_ms=float(np.mean(latencies)) if latencies else 0.0,
            latency_p50_ms=float(np.median(latencies)) if latencies else 0.0,
            latency_p95_ms=float(np.percentile(latencies, 95)) if latencies else 0.0,
            errors=errors,
        )

        # Per-category accuracy
        by_category: Dict[str, List[bool]] = {}
        for r in results:
            cat = ""
            for row in self.df.to_dict("records"):
                if str(row.get("index", "")).strip() == r.index:
                    cat = str(row.get("category", "unknown"))
                    break
            if cat not in by_category:
                by_category[cat] = []
            by_category[cat].append(r.is_correct)

        summary.per_category = {
            cat: sum(vals) / len(vals) if vals else 0.0
            for cat, vals in by_category.items()
        }

        return summary


# ---------------------------------------------------------------------------
# Output Formatters
# ---------------------------------------------------------------------------

def save_results_json(
    results: List[EvalResult],
    summary: EvalSummary,
    output_path: str,
) -> None:
    """Save evaluation results to JSON file."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    output = {
        "summary": asdict(summary),
        "per_sample": [asdict(r) for r in results],
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Results saved to: {output_path}")


def save_results_csv(
    results: List[EvalResult],
    output_path: str,
) -> None:
    """Save per-sample results to CSV."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    rows = []
    for r in results:
        rows.append({
            "index": r.index,
            "question": r.question[:200],
            "gt_label": r.gt_label,
            "pred_label": r.pred_label,
            "confidence": r.confidence,
            "option_distribution": json.dumps(r.option_distribution, sort_keys=True),
            "distribution_source": r.distribution_source,
            "sample_count": r.sample_count,
            "sampling_temperature": r.sampling_temperature or "",
            "is_correct": r.is_correct,
            "latency_ms": round(r.latency_ms, 2),
            "error": r.error or "",
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"Per-sample CSV saved to: {output_path}")


def print_summary(summary: EvalSummary) -> None:
    """Print evaluation summary to console."""
    print()
    print("=" * 60)
    print(f"EVALUATION SUMMARY: {summary.model_name}")
    print("=" * 60)
    print(f"  Accuracy:       {summary.accuracy:.4f} ({summary.correct_count}/{summary.total_samples})")
    print(f"  Errors:         {summary.errors}")
    print(f"  Latency (avg):  {summary.latency_avg_ms:.1f} ms")
    print(f"  Latency (p50):  {summary.latency_p50_ms:.1f} ms")
    print(f"  Latency (p95):  {summary.latency_p95_ms:.1f} ms")

    if summary.per_category:
        print(f"\n  Per-Category Accuracy:")
        for cat, acc in sorted(summary.per_category.items(), key=lambda x: -x[1]):
            print(f"    {cat:40s} {acc:.4f}")

    print("=" * 60)


def print_results_table(
    results: List[EvalResult],
    max_show: int = 20,
) -> None:
    """Print a table of results."""
    print()
    print(f"{'Index':>6}  {'GT':>2}  {'Pred':>2}  {'Conf':>6}  {'OK':>3}  Question")
    print("-" * 80)
    for r in results[:max_show]:
        q = r.question.replace("\n", " ")[:50]
        status = "✓" if r.is_correct else "✗"
        print(f"{r.index:>6}  {r.gt_label:>2}  {r.pred_label:>2}  {r.confidence:>6.3f}  {status:>3}  {q}")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate VLMs on Bench-C (clean or corrupted)"
    )
    parser.add_argument(
        "--tsv",
        type=str,
        required=True,
        help=(
            "Path to the TSV to evaluate. Use data/bench_c/bench_c.tsv for "
            "clean evaluation, or a TSV generated by src.prepare_corrupted_tsv "
            "inside data/bench_c_corrupted/<distortion>/<severity>/ for corrupted evaluation."
        ),
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["local", "api"],
        default="api",
        help="Inference mode (local or api)",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["vllm", "hf", "openai", "claude"],
        default="openai",
        help="Model backend",
    )
    # Local backend args
    parser.add_argument("--model_path", type=str, help="Local model path (for vLLM/HF)")
    # API backend args
    parser.add_argument("--api_base", type=str, help="API base URL (for OpenAI-compatible)")
    parser.add_argument("--api_key", type=str, default=None, help="API key")
    parser.add_argument("--model", type=str, help="Model name")
    # Common args
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--image_root", type=str, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument(
        "--distribution_mode",
        type=str,
        choices=["none", "auto", "logits", "sampling"],
        default="none",
        help=(
            "How to produce option distributions. auto tries logits/likelihood "
            "scores first and falls back to repeated sampling only when direct "
            "scores are unavailable."
        ),
    )
    parser.add_argument(
        "--sample_count",
        type=int,
        default=32,
        help="Number of repeated decodes for --distribution_mode sampling",
    )
    parser.add_argument(
        "--sampling_temperature",
        type=float,
        default=0.7,
        help="Temporary backend temperature used for black-box distribution sampling",
    )
    parser.add_argument("--output", type=str, required=True, help="Output JSON path")
    parser.add_argument("--save_csv", action="store_true", help="Also save per-sample CSV")
    parser.add_argument("--verbose", action="store_true", help="Print per-sample results table")

    args = parser.parse_args()

    # Build backend kwargs
    backend_kwargs = {
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }

    if args.mode == "local":
        if not args.model_path:
            parser.error("--model_path required for local mode")
        backend_kwargs["model_path"] = args.model_path
        if args.backend == "vllm":
            backend_kwargs["api_base"] = args.api_base or "http://localhost:8000/v1"
            backend_kwargs["api_key"] = args.api_key or "EMPTY"
        elif args.backend == "hf":
            backend_kwargs["device"] = "cuda" if _has_cuda() else "cpu"
    elif args.mode == "api":
        if args.backend == "openai":
            if not args.api_base:
                parser.error("--api_base required for OpenAI backend")
            backend_kwargs["api_base"] = args.api_base
            backend_kwargs["model"] = args.model or "gpt-4o"
            backend_kwargs["api_key"] = args.api_key
        elif args.backend == "claude":
            backend_kwargs["model"] = args.model or "claude-sonnet-4-20250514"
            backend_kwargs["api_key"] = args.api_key

    print(f"Creating backend: mode={args.mode}, backend={args.backend}")
    backend = create_backend(args.mode, args.backend, **backend_kwargs)

    print(f"Loading Bench-C from: {args.tsv}")
    evaluator = BenchCEvaluator(
        tsv_path=args.tsv,
        backend=backend,
        image_root=args.image_root,
        max_samples=args.max_samples,
        num_workers=args.num_workers,
        distribution_mode=args.distribution_mode,
        sample_count=args.sample_count,
        sampling_temperature=args.sampling_temperature,
    )
    print(f"Loaded {len(evaluator.df)} samples")

    print(f"\nRunning evaluation...")
    results, summary = evaluator.evaluate()

    print_summary(summary)

    save_results_json(results, summary, args.output)

    if args.save_csv:
        csv_path = args.output.replace(".json", "_per_sample.csv")
        save_results_csv(results, csv_path)

    if args.verbose:
        print_results_table(results)


def _has_cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


if __name__ == "__main__":
    main()
