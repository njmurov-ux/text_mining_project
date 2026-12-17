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


def load_nli(*_args, **_kwargs):
    raise PhaseNotRun(
        "The NLI model is not loaded in Phases 0–2. Load it only after the pilot has been reviewed."
    )


def score_entailment(*_args, **_kwargs) -> dict[str, Any]:
    raise PhaseNotRun("Entailment scoring belongs to Phase 3 and was not run.")
