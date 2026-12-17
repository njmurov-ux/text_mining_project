"""Natural-language inference hook for Phase 3.

The pilot does not load or evaluate the NLI model. The label map is read from
the model configuration at load time and rejected unless it contains
entailment, neutral, and contradiction. Softmax outputs are not treated as
calibrated probabilities of answer correctness.
"""

from __future__ import annotations

import re
from typing import Any

NLI_MODEL_ID = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
_RENDERED = re.compile(r'^For "(?P<subject>.*)", identify the following: (?P<relation>.*)\.$')


class PhaseNotRun(RuntimeError):
    """Raised when a later-phase operation is invoked during the pilot."""


def proposition_from_question_answer(question: str, answer: str) -> str:
    """Deterministic statement used later as an NLI hypothesis.

    This is a template, not a trained generator. It will need a manual quality
    check on a sample before any NLI feature is used in a model.
    """
    match = _RENDERED.match((question or "").strip())
    answer_text = (answer or "").strip() or "unknown"
    if match:
        subject = match.group("subject").strip()
        relation = match.group("relation").strip()
        return f"{answer_text} is the {relation} of {subject}."
    return f"{answer_text} is the answer to: {(question or '').strip()}"


def load_nli(model_id: str = NLI_MODEL_ID, revision: str | None = None):
    """Load the pinned NLI model and reject an unexpected label map.

    Softmax outputs are scores for the three NLI labels. They are not
    probabilities that an intermediate answer is correct.
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision)
    model.eval()
    names = {int(index): str(label).lower() for index, label in model.config.id2label.items()}
    if set(names.values()) != {"entailment", "neutral", "contradiction"}:
        raise RuntimeError(f"NLI label map is not entailment/neutral/contradiction: {names}")
    loaded = getattr(model.config, "_commit_hash", None)
    if revision and loaded and loaded != revision:
        raise RuntimeError(f"Loaded NLI revision {loaded} does not match requested {revision}.")
    label_to_id = {label: index for index, label in names.items()}
    return tokenizer, model, label_to_id, loaded or revision


def score_entailment(tokenizer, model, label_to_id: dict[str, int], premise: str, hypothesis: str, max_length: int = 512) -> dict[str, Any]:
    """Score premise=passage, hypothesis=proposition. Truncation is recorded."""
    import torch
    import torch.nn.functional as F

    encoded = tokenizer(
        premise,
        hypothesis,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    truncated = int(encoded["input_ids"].shape[1]) >= max_length
    encoded = {key: value.to(model.device) for key, value in encoded.items()}
    with torch.inference_mode():
        logits = model(**encoded).logits[0]
    probabilities = F.softmax(logits.float(), dim=-1)
    return {
        "entailment": float(probabilities[label_to_id["entailment"]]),
        "neutral": float(probabilities[label_to_id["neutral"]]),
        "contradiction": float(probabilities[label_to_id["contradiction"]]),
        "truncated": truncated,
    }
