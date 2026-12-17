"""Answer and retrieval metrics.

Answer normalization, exact match, and token F1 follow the official MuSiQue
implementation in ``metrics/answer.py`` (SQuAD-style normalization). Intermediate
answers in MuSiQue-Ans have a single annotated string. Final answers may have
aliases. The score for an instance is the maximum over the reference strings.
"""

from __future__ import annotations

import collections
import re
import string
from typing import Iterable, Sequence


def normalize_answer(text: str | None) -> str:
    """Lowercase and remove ASCII punctuation, articles, and extra whitespace."""
    if text is None:
        return ""

    def remove_articles(value: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", value, flags=re.UNICODE)

    def white_space_fix(value: str) -> str:
        return " ".join(value.split())

    def remove_punc(value: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in value if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(text.lower())))


def get_tokens(text: str | None) -> list[str]:
    if not text:
        return []
    normalized = normalize_answer(text)
    if not normalized:
        return []
    return normalized.split()


def compute_exact(gold: str, prediction: str) -> int:
    return int(normalize_answer(gold) == normalize_answer(prediction))


def compute_f1(gold: str, prediction: str) -> float:
    gold_tokens = get_tokens(gold)
    pred_tokens = get_tokens(prediction)
    if len(gold_tokens) == 0 or len(pred_tokens) == 0:
        return float(gold_tokens == pred_tokens)
    common = collections.Counter(gold_tokens) & collections.Counter(pred_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return (2 * precision * recall) / (precision + recall)


def metric_max_over_ground_truths(metric_fn, prediction: str, ground_truths: Sequence[str]):
    if not ground_truths:
        return metric_fn("", prediction)
    return max(metric_fn(gold, prediction) for gold in ground_truths)


def exact_match(prediction: str, ground_truths: Sequence[str]) -> int:
    return int(metric_max_over_ground_truths(compute_exact, prediction, ground_truths))


def token_f1(prediction: str, ground_truths: Sequence[str]) -> float:
    return float(metric_max_over_ground_truths(compute_f1, prediction, ground_truths))


def is_abstention(prediction: str | None) -> bool:
    return normalize_answer(prediction) == normalize_answer("insufficient evidence")


def answer_state(parsed_answer: str | None, parse_ok: bool, abstained: bool | None = None) -> str:
    """Classify a reader output before it can be substituted into a later question.

    ``valid`` may be substituted. ``abstention`` and ``malformed`` may not.
    Reaching the token limit does not by itself make an answer malformed.
    """
    if abstained or is_abstention(parsed_answer):
        return "abstention"
    if not parse_ok or not (parsed_answer or "").strip():
        return "malformed"
    return "valid"


def contains_token_span(answer: str, text: str) -> bool:
    """True when the normalized answer is a contiguous token span of the text."""
    answer_tokens = get_tokens(answer)
    text_tokens = get_tokens(text)
    if not answer_tokens or len(answer_tokens) > len(text_tokens):
        return False
    width = len(answer_tokens)
    return any(text_tokens[index : index + width] == answer_tokens for index in range(len(text_tokens) - width + 1))


def token_jaccard(left: str, right: str) -> float:
    left_set = set(get_tokens(left))
    right_set = set(get_tokens(right))
    if not left_set and not right_set:
        return 1.0
    if not left_set or not right_set:
        return 0.0
    return len(left_set & right_set) / len(left_set | right_set)


def token_recall(query: str, document: str) -> float:
    query_tokens = get_tokens(query)
    if not query_tokens:
        return 0.0
    document_set = set(get_tokens(document))
    return sum(token in document_set for token in query_tokens) / len(query_tokens)


def support_counts(predicted: Iterable[int], gold: Iterable[int]) -> dict[str, float]:
    predicted_set = set(predicted)
    gold_set = set(gold)
    true_positive = len(predicted_set & gold_set)
    precision = true_positive / len(predicted_set) if predicted_set else 0.0
    recall = true_positive / len(gold_set) if gold_set else 0.0
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "hit_any": float(true_positive > 0),
        "hit_all": float(bool(gold_set) and gold_set <= predicted_set),
        "n_predicted": float(len(predicted_set)),
        "n_gold": float(len(gold_set)),
    }


def mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def summarize_binary(values: Sequence[int | bool | float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "n_positive": 0, "rate": None}
    numeric = [float(value) for value in values]
    n_positive = int(round(sum(numeric))) if all(value in (0.0, 1.0) for value in numeric) else None
    return {
        "n": len(numeric),
        "n_positive": n_positive if n_positive is not None else sum(value > 0 for value in numeric),
        "rate": mean(numeric),
    }
