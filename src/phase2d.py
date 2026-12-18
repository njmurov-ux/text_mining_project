"""Phase 2d retrieval-corpus diagnostics.

The search index stores paragraph title and text only. Support flags, gold
answers, and held-out questions are not part of corpus construction.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np

from src.corpus import passage_hash
from src.prompts import resolve_subquestion


def gold_bridge_queries(example) -> list[tuple[int, str, list[int]]]:
    """Per-hop queries that substitute annotated earlier answers.

    This matches ``src.pipeline.oracle_bridge_queries``. It diagnoses retrieval
    and is not a sequential reader run.
    """
    queries = []
    for step in example.decomposition:
        prior = {earlier.position: earlier.answer for earlier in example.decomposition if earlier.position < step.position}
        queries.append((step.position, resolve_subquestion(step.question, prior), [step.paragraph_support_idx]))
    return queries


DIAGNOSTIC_SAMPLE_SIZE = 160
BOOTSTRAP_DRAWS = 5000
BOOTSTRAP_SEED = 20261217


def add_document(documents: list[dict], by_hash: dict[str, int], title: str, text: str) -> int:
    """Insert a paragraph if its normalized text is new. Return the row index."""
    digest = passage_hash(title, text)
    existing = by_hash.get(digest)
    if existing is not None:
        return existing
    row = len(documents)
    documents.append(
        {
            "global_id": f"w{row + 1:06d}",
            "title": title or "",
            "text": text or "",
            "content_hash": digest,
        }
    )
    by_hash[digest] = row
    return row


def constituent_ids_from_question_id(question_id: str) -> set[str]:
    tail = question_id.split("__", 1)[-1]
    return {part for part in tail.split("_") if part}


def largest_remainder(counts: Mapping[str, int], total: int) -> dict[str, int]:
    population = sum(counts.values())
    if population <= 0 or total <= 0:
        return {key: 0 for key in counts}
    raw = {key: total * count / population for key, count in counts.items()}
    base = {key: int(raw[key]) for key in raw}
    left = total - sum(base.values())
    order = sorted(raw, key=lambda key: (-(raw[key] - base[key]), key))
    for key in order[:left]:
        base[key] += 1
    return base


def select_diagnostic_ids(
    candidates: Sequence[Mapping],
    reserved_ids: set[str],
    reserved_constituents: set[str],
    size: int = DIAGNOSTIC_SAMPLE_SIZE,
    seed: int = BOOTSTRAP_SEED,
) -> list[str]:
    """Draw a reproducible two-hop sample before any retrieval scores exist.

    Questions already reserved for pilot, calibration, development, or
    evaluation are excluded. Zero constituent overlap is used first.
    """
    pool = [row for row in candidates if row["question_id"] not in reserved_ids]
    zero = [row for row in pool if reserved_constituents.isdisjoint(row["constituents"])]
    rest = [row for row in pool if not reserved_constituents.isdisjoint(row["constituents"])]
    chosen = _stratified_draw(zero, size, seed)
    if len(chosen) < size:
        extra = _stratified_draw(rest, size - len(chosen), seed + 1)
        chosen.extend(extra)
    return [row["question_id"] for row in chosen[:size]]


def _stratified_draw(rows: Sequence[Mapping], size: int, seed: int) -> list[Mapping]:
    if size <= 0 or not rows:
        return []
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["answer_type"]] = counts.get(row["answer_type"], 0) + 1
    quotas = largest_remainder(counts, min(size, len(rows)))
    rng = np.random.default_rng(seed)
    grouped: dict[str, list[Mapping]] = {key: [] for key in quotas}
    for row in rows:
        grouped[row["answer_type"]].append(row)
    picked: list[Mapping] = []
    for key in sorted(quotas):
        block = list(grouped[key])
        rng.shuffle(block)
        picked.extend(block[: quotas[key]])
    rng.shuffle(picked)
    return picked


def rank_in_subset(scores: np.ndarray, subset: np.ndarray | None, support_row: int | None) -> dict:
    """Rank one supporting row inside a candidate subset. Ties break toward a lower row index.

    ``subset is None`` ranks against the full score vector.
    """
    if support_row is None:
        return {"coverage": False, "rank": None, "top1": None, "margin": None, "top_rows": []}
    if subset is None:
        subset = np.arange(len(scores), dtype=np.int64)
        covered = 0 <= support_row < len(scores)
    else:
        subset = np.asarray(subset, dtype=np.int64)
        covered = bool(np.any(subset == support_row))
    if not covered:
        return {"coverage": False, "rank": None, "top1": None, "margin": None, "top_rows": []}
    sub_scores = scores[subset]
    order = np.lexsort((subset, -sub_scores))
    ranked_rows = subset[order]
    position = int(np.where(ranked_rows == support_row)[0][0]) + 1
    top_scores = sub_scores[order]
    margin = float(top_scores[0] - top_scores[1]) if len(top_scores) > 1 else None
    return {
        "coverage": True,
        "rank": position,
        "top1": float(top_scores[0]),
        "margin": margin,
        "top_rows": ranked_rows[:10].tolist(),
        "top_scores": [float(value) for value in top_scores[:10]],
    }


def hop_metrics(rank: int | None, coverage: bool) -> dict:
    def hit(depth: int) -> int:
        return int(coverage and rank is not None and rank <= depth)

    recall_10 = hit(10)
    return {
        "coverage": coverage,
        "ranking_failure": bool(coverage and not hit(3)),
        "coverage_failure": not coverage,
        "recall_at_1": hit(1),
        "recall_at_3": hit(3),
        "recall_at_10": recall_10,
        "rr_at_10": (1.0 / rank) if recall_10 and rank else 0.0,
        "support_rank": rank,
    }


def question_mean_recall(hop_recalls: Sequence[float]) -> float:
    if not hop_recalls:
        return 0.0
    return float(sum(hop_recalls) / len(hop_recalls))


def paired_bootstrap(question_ids: Sequence[str], left: Mapping[str, float], right: Mapping[str, float], seed: int = BOOTSTRAP_SEED, draws: int = BOOTSTRAP_DRAWS) -> dict:
    """Question-level bootstrap of mean(right) - mean(left). Both hops must already be inside each value."""
    ids = [question_id for question_id in question_ids if question_id in left and question_id in right]
    if not ids:
        return {"n": 0, "mean_difference": None, "bootstrap_ci95": None}
    base_left = np.asarray([left[question_id] for question_id in ids], dtype=float)
    base_right = np.asarray([right[question_id] for question_id in ids], dtype=float)
    point = float(base_right.mean() - base_left.mean())
    rng = np.random.default_rng(seed)
    samples = np.empty(draws, dtype=float)
    n = len(ids)
    for draw in range(draws):
        take = rng.integers(0, n, n)
        samples[draw] = float(base_right[take].mean() - base_left[take].mean())
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return {
        "n_questions": n,
        "mean_left": float(base_left.mean()),
        "mean_right": float(base_right.mean()),
        "mean_difference": point,
        "bootstrap_ci95": [float(lo), float(hi)],
        "bootstrap_draws": draws,
        "seed": seed,
    }


def hop_transitions(left: Iterable[int], right: Iterable[int]) -> dict:
    success_to_failure = failure_to_success = stay_success = stay_failure = 0
    for before, after in zip(left, right):
        if before and not after:
            success_to_failure += 1
        elif after and not before:
            failure_to_success += 1
        elif before and after:
            stay_success += 1
        else:
            stay_failure += 1
    return {
        "success_to_failure": success_to_failure,
        "failure_to_success": failure_to_success,
        "stay_success": stay_success,
        "stay_failure": stay_failure,
        "net": failure_to_success - success_to_failure,
    }
