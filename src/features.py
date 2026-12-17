"""Uncertainty features that do not use gold labels.

Natural-language-inference features are intentionally absent until Phase 3.
Changing a later statistical model must not require these functions to read
annotated answers or supporting-paragraph labels.
"""

from __future__ import annotations

from typing import Any, Mapping

from src.evaluation import token_jaccard, token_recall
from src.passages import format_passage
from src.pipeline import passage_answer_occurrence, usable_answer

FEATURE_NAMES = [
    "bm25_max",
    "bm25_mean_retrieved",
    "bm25_margin",
    "dense_max",
    "dense_mean_retrieved",
    "dense_margin",
    "question_token_recall_max",
    "answer_in_retrieved",
    "answer_occurrence_status",
    "answer_passage_jaccard_max",
    "mean_answer_logprob",
    "min_answer_logprob",
    "answer_characters",
    "generated_tokens",
]

_GOLD_KEYS = {"gold", "exact_match", "token_f1", "is_supporting", "paragraph_support_idx", "answer_aliases"}


def _margin(scores: dict[Any, float], order: list[int] | None) -> tuple[float | None, float | None, float | None]:
    if not scores or not order:
        return None, None, None
    normalized = {int(key): float(value) for key, value in scores.items()}
    order = [int(idx) for idx in order]
    best = normalized[order[0]]
    mean = sum(normalized[idx] for idx in order[:3]) / min(3, len(order))
    second = normalized[order[1]] if len(order) > 1 else best
    return best, mean, best - second


def extract_hop_features(hop: Mapping[str, Any]) -> dict[str, float | int | None]:
    """Features for one generated hop. Gold keys on the record are ignored."""
    leaked = _GOLD_KEYS & set(hop)
    if leaked:
        raise ValueError(f"Refusing to extract features from a record that still contains gold fields: {sorted(leaked)}")
    scores = hop.get("retrieval_scores") or {}
    retrieved = hop.get("retrieved") or []
    question = hop.get("question") or ""
    generation = hop.get("generation") or {}
    answer = generation.get("parsed_answer") or ""
    bm25_max, bm25_mean, bm25_margin = _margin(scores.get("bm25_scores") or {}, scores.get("bm25_order"))
    dense_max, dense_mean, dense_margin = _margin(scores.get("dense_scores") or {}, scores.get("dense_order"))
    recalls = [token_recall(question, format_passage(item.get("title") or "", item.get("text") or "")) for item in retrieved]
    state = usable_answer(generation) if generation else "malformed"
    if state == "valid":
        overlaps = [token_jaccard(answer, format_passage(item.get("title") or "", item.get("text") or "")) for item in retrieved]
    else:
        overlaps = []
    in_evidence, occurrence_status = passage_answer_occurrence(answer, retrieved)
    return {
        "bm25_max": bm25_max,
        "bm25_mean_retrieved": bm25_mean,
        "bm25_margin": bm25_margin,
        "dense_max": dense_max,
        "dense_mean_retrieved": dense_mean,
        "dense_margin": dense_margin,
        "question_token_recall_max": max(recalls) if recalls else None,
        "answer_in_retrieved": in_evidence,
        "answer_occurrence_status": occurrence_status,
        "answer_passage_jaccard_max": max(overlaps) if overlaps else None,
        "mean_answer_logprob": generation.get("mean_answer_logprob"),
        "min_answer_logprob": generation.get("min_answer_logprob"),
        "answer_characters": len(answer),
        "generated_tokens": generation.get("generated_tokens"),
    }
