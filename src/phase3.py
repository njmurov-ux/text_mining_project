"""Phase 3 corpus extension, prompt selection, and calibration helpers.

The frozen retrieval corpus may include unlabeled paragraph title and text
from the official validation file. Question text, answers, decompositions,
and supporting-paragraph flags from that file are not retained.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

import numpy as np

from src.phase2d import add_document, constituent_ids_from_question_id, select_diagnostic_ids

PHASE2D_CORPUS_ID = "ad4166942627707b"
PHASE2D_UNIQUE = 84424
PROMPT_COMPARISON_SIZE = 100
SELECTION_SEED = 20261217
PREDEFINED_LOGISTIC_C = 1.0
DETERIORATION_LIMIT = 0.05

SELECTION_RULE = {
    "frozen_before_results": True,
    "seed": SELECTION_SEED,
    "comparison_size": PROMPT_COMPARISON_SIZE,
    "conservative_prompt": "reader_v2",
    "best_effort_prompt": "reader_v2_best_effort",
    "coverage": "Share of hop-1 outputs that are neither abstentions nor malformed.",
    "semantic_success": "Share of hop-1 outputs labeled semantically correct. Abstentions are not successes. Denominator is every comparison question.",
    "final_exact_match": "Exact match of the final answer, with abstained trajectories counted as incorrect.",
    "prefer_best_effort_when": (
        "Best-effort coverage is strictly higher, and neither semantic success "
        "nor final exact match is more than 0.05 lower than reader_v2."
    ),
    "pause_when": (
        "Semantic success or final exact match falls by more than 0.05, "
        "or coverage does not improve while the two accuracy measures move in opposite directions."
    ),
    "do_not_select_for_more_factual_errors": True,
    "factual_error_rate_is_not_a_selection_criterion": True,
}


def corpus_fingerprint(documents: Sequence[Mapping[str, str]]) -> str:
    digest = hashlib.sha256()
    for document in documents:
        digest.update(str(document["global_id"]).encode("utf-8"))
        digest.update(b"\t")
        digest.update(str(document["content_hash"]).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()[:16]


def iter_unlabeled_paragraphs(path: Path) -> Iterator[tuple[str, str]]:
    """Yield paragraph title and text. No other fields are returned.

    The JSON line is parsed only so the paragraph list can be read. Question
    text, answers, decompositions, and support flags are discarded with the line.
    """
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            paragraphs = payload.get("paragraphs") or []
            ordered = sorted(paragraphs, key=lambda item: int(item.get("idx", 0)))
            for paragraph in ordered:
                title = str(paragraph.get("title") or "")
                text = str(paragraph.get("paragraph_text") or paragraph.get("text") or "")
                yield title, text


def append_unlabeled_file(documents: list[dict], by_hash: dict[str, int], path: Path) -> int:
    """Add paragraphs from one file. Return the number of paragraph copies seen."""
    seen = 0
    for title, text in iter_unlabeled_paragraphs(path):
        seen += 1
        add_document(documents, by_hash, title, text)
    return seen


def prompt_comparison_ids(diagnostic_rows: Sequence[Mapping], size: int = PROMPT_COMPARISON_SIZE) -> list[str]:
    """Draw a reproducible subset of the Phase 2d diagnostic sample.

    The draw uses answer type only. Retrieval scores are not an input.
    """
    candidates = []
    for row in diagnostic_rows:
        question_id = row["question_id"]
        candidates.append(
            {
                "question_id": question_id,
                "answer_type": row["answer_type"],
                "constituents": constituent_ids_from_question_id(question_id),
            }
        )
    return select_diagnostic_ids(candidates, set(), set(), size=size, seed=SELECTION_SEED)


def apply_prompt_selection(conservative: Mapping[str, float], best_effort: Mapping[str, float]) -> dict:
    """Apply the frozen rule. The inputs are rates already computed from labels."""
    coverage_gain = float(best_effort["coverage"]) - float(conservative["coverage"])
    semantic_drop = float(conservative["semantic_success"]) - float(best_effort["semantic_success"])
    exact_drop = float(conservative["final_exact_match"]) - float(best_effort["final_exact_match"])
    flagged = semantic_drop > DETERIORATION_LIMIT or exact_drop > DETERIORATION_LIMIT
    if flagged:
        decision = "pause"
        selected = None
        reason = "A drop larger than five percentage points is flagged for review."
    elif coverage_gain > 0 and semantic_drop <= DETERIORATION_LIMIT and exact_drop <= DETERIORATION_LIMIT:
        decision = "select"
        selected = "reader_v2_best_effort"
        reason = "Best-effort increases coverage without a drop beyond the five-point flag."
    elif coverage_gain <= 0 and semantic_drop <= 0 and exact_drop <= 0:
        decision = "select"
        selected = "reader_v2"
        reason = "Best-effort does not increase coverage, and reader_v2 is not worse on either accuracy measure."
    else:
        decision = "pause"
        selected = None
        reason = "Coverage and accuracy move in opposite directions inside the review band."
    return {
        "decision": decision,
        "selected_prompt": selected,
        "reason": reason,
        "coverage_gain": coverage_gain,
        "semantic_drop": semantic_drop,
        "final_exact_match_drop": exact_drop,
        "flagged_for_researcher_review": flagged or decision == "pause",
        "rule": SELECTION_RULE,
    }


def clip_probability(value: float, eps: float = 1e-4) -> float:
    return float(min(1.0 - eps, max(eps, value)))


def connected_group_ids(question_ids: Iterable[str]) -> dict[str, str]:
    """Map each question to a group id. Questions that share a constituent id are grouped."""
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: str, right: str) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    ids = list(question_ids)
    for question_id in ids:
        union(question_id, question_id)
        for part in constituent_ids_from_question_id(question_id):
            union(question_id, f"constituent:{part}")
    roots = {question_id: find(question_id) for question_id in ids}
    order = sorted(set(roots.values()))
    labels = {root: f"g{index:04d}" for index, root in enumerate(order)}
    return {question_id: labels[root] for question_id, root in roots.items()}


def questions_linked_to(source_ids: Sequence[str], other_ids: Sequence[str]) -> list[str]:
    other_parts = set()
    for question_id in other_ids:
        other_parts |= constituent_ids_from_question_id(question_id)
    return sorted(
        question_id
        for question_id in source_ids
        if not constituent_ids_from_question_id(question_id).isdisjoint(other_parts)
    )


def grouped_resample_indices(group_labels: Sequence[str], rng: np.random.Generator) -> np.ndarray:
    """Resample whole groups, then expand back to row indices."""
    groups: dict[str, list[int]] = {}
    for index, label in enumerate(group_labels):
        groups.setdefault(label, []).append(index)
    keys = list(groups)
    drawn = rng.choice(len(keys), size=len(keys), replace=True)
    chosen = []
    for draw in drawn:
        chosen.extend(groups[keys[int(draw)]])
    return np.asarray(chosen, dtype=np.int64)
