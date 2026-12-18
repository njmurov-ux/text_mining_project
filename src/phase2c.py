"""Phase 2c helpers that do not load a reader.

Retrieval for the shared corpus uses only document text. Gold labels are applied
later, in the evaluation block of each trace.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from src.corpus import CorpusDocument
from src.evaluation import contains_token_span, token_recall
from src.passages import format_passage
from src.pipeline import passage_answer_occurrence
from src.prompts import RENDER_VERSION
from src.retrieval import tokenize

REFORMULATION_PROMPT_VERSION = "reformulation_v1"
SUFFICIENCY_PROMPT_VERSION = "sufficiency_v1"

REFORMULATION_SYSTEM = (
    "Rewrite the question as one search query for finding a document. "
    "Preserve the meaning and the relation the question asks for. "
    "Do not answer the question. "
    "Do not add entities, dates, or facts that are not already in the question. "
    "Return only the rewritten query."
)

SUFFICIENCY_SYSTEM = (
    "Given the subquestion and the retrieved evidence, determine whether the evidence "
    "provides sufficient information to answer the subquestion. The necessary fact must "
    "be explicitly stated or reasonably inferable from the evidence. A mere mention of "
    "the relevant entity is not sufficient. Respond only with Yes or No."
)

PRIMARY_FEATURES = [
    "generation_mean_logprob",
    "generation_min_logprob",
    "dense_max_score",
    "dense_score_margin",
    "retriever_agreement",
    "answer_occurrence",
    "question_token_recall",
    "evidence_sufficiency_score",
]


def reformulation_messages(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": REFORMULATION_SYSTEM},
        {"role": "user", "content": f"Question: {question.strip()}\n\nQuery:"},
    ]


def sufficiency_messages(question: str, passages: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    blocks = []
    for rank, passage in enumerate(passages, start=1):
        blocks.append(f"[{rank}] {format_passage(passage.get('title') or '', passage.get('text') or '')}")
    joined = "\n\n".join(blocks) if blocks else "[no passages]"
    user = f"Subquestion: {question.strip()}\n\nEvidence:\n{joined}\n\nSufficient:"
    return [
        {"role": "system", "content": SUFFICIENCY_SYSTEM},
        {"role": "user", "content": user},
    ]


def parse_reformulation(raw: str) -> str:
    lines = [line.strip() for line in (raw or "").splitlines() if line.strip()]
    if not lines:
        return ""
    text = lines[0]
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        text = text[1:-1].strip()
    return text


def yes_no_score(yes_logprob: float, no_logprob: float) -> float:
    """Normalize two continuation log-probabilities. This is not a calibrated probability."""
    return 1.0 / (1.0 + math.exp(no_logprob - yes_logprob))


def retriever_agreement(dense_ids: Sequence[Any], bm25_ids: Sequence[Any], depth: int = 3) -> float | None:
    if depth <= 0:
        return None
    dense = list(dense_ids)[:depth]
    bm25 = list(bm25_ids)[:depth]
    if len(dense) < depth or len(bm25) < depth:
        return None
    return len(set(dense) & set(bm25)) / float(depth)


def pack_passages(
    original: Sequence[Mapping[str, str]],
    additional: Sequence[Mapping[str, str]],
    fits: Callable[[Sequence[Mapping[str, str]]], bool],
) -> dict[str, Any]:
    """Keep the original passages, then append unseen passages that still fit.

    ``fits`` receives the candidate list and returns whether it is inside the
    context budget. Original passages are retained even when that requires
    shortening them. Additional passages that cannot be added are excluded.
    """
    kept = [dict(item) for item in original]
    truncated = 0
    while kept and not fits(kept):
        longest = max(range(len(kept)), key=lambda index: len(kept[index].get("text") or ""))
        text = kept[longest].get("text") or ""
        if len(text) < 80:
            break
        kept[longest]["text"] = text[: int(len(text) * 0.8)]
        truncated += 1
    included_extra = []
    excluded = []
    seen = {item.get("global_id", item.get("idx")) for item in kept}
    for passage in additional:
        identity = passage.get("global_id", passage.get("idx"))
        if identity in seen:
            excluded.append({"global_id": identity, "reason": "duplicate"})
            continue
        candidate = dict(passage)
        trial = kept + [candidate]
        if fits(trial):
            kept.append(candidate)
            included_extra.append(candidate)
            seen.add(identity)
            continue
        shortened = dict(candidate)
        text = shortened.get("text") or ""
        did_truncate = False
        while len(text) >= 80:
            text = text[: int(len(text) * 0.8)]
            shortened["text"] = text
            did_truncate = True
            if fits(kept + [shortened]):
                kept.append(shortened)
                included_extra.append(shortened)
                seen.add(identity)
                truncated += 1
                break
        else:
            excluded.append({"global_id": identity, "reason": "budget", "truncated_attempt": did_truncate})
    return {
        "passages": kept,
        "n_original": len(original),
        "n_additional_included": len(included_extra),
        "n_excluded": len(excluded),
        "n_truncated_events": truncated,
        "excluded": excluded,
        "new_evidence": bool(included_extra),
    }


class SharedIndex:
    """BM25 plus an optional dense matrix over a shared document list."""

    def __init__(self, documents: Sequence[CorpusDocument]) -> None:
        self.documents = list(documents)
        self.by_id = {doc.global_id: index for index, doc in enumerate(self.documents)}
        self.formatted = [format_passage(doc.title, doc.text) for doc in self.documents]
        self._bm25 = BM25Okapi([tokenize(text) for text in self.formatted])
        self.matrix: np.ndarray | None = None

    def set_embeddings(self, matrix: np.ndarray) -> None:
        if len(matrix) != len(self.documents):
            raise ValueError("Embedding rows do not match the corpus.")
        self.matrix = np.asarray(matrix, dtype=np.float32)

    def search(
        self,
        query: str,
        depth: int = 3,
        restrict_to: Sequence[str] | None = None,
        query_vector: np.ndarray | None = None,
    ) -> dict[str, Any]:
        if query_vector is not None:
            self.prepare_query(query_vector)
        allowed = None if restrict_to is None else [self.by_id[item] for item in restrict_to if item in self.by_id]
        dense_order = self._dense_order(query, allowed)
        bm25_order = self._bm25_order(query, allowed)
        return {
            "query": query,
            "dense": [self._hit(index, rank, "dense", dense_order) for rank, index in enumerate(dense_order[:depth], start=1)],
            "bm25": [self._hit(index, rank, "bm25", bm25_order) for rank, index in enumerate(bm25_order[:depth], start=1)],
            "dense_ids": [self.documents[index].global_id for index in dense_order[:depth]],
            "bm25_ids": [self.documents[index].global_id for index in bm25_order[:depth]],
            "dense_scores_top2": [self._dense_score(query, index) for index in dense_order[:2]],
        }

    def _hit(self, index: int, rank: int, method: str, order: Sequence[int]) -> dict[str, Any]:
        doc = self.documents[index]
        if method == "dense":
            score = self._dense_score_by_index(index)
        else:
            score = self._bm25_score_by_index(index)
        return {
            "global_id": doc.global_id,
            "title": doc.title,
            "text": doc.text,
            "score": score,
            "rank": rank,
            "method": method,
        }

    def _restrict_mask(self, allowed: Sequence[int] | None) -> np.ndarray | None:
        if allowed is None:
            return None
        mask = np.full(len(self.documents), -np.inf, dtype=np.float32)
        for index in allowed:
            mask[index] = 0.0
        return mask

    def _dense_order(self, query: str, allowed: Sequence[int] | None) -> list[int]:
        if self.matrix is None or self._query_vector is None:
            return []
        scores = self.matrix @ self._query_vector
        if allowed is not None:
            mask = np.full(len(scores), -np.inf, dtype=np.float32)
            mask[list(allowed)] = scores[list(allowed)]
            scores = mask
        order = sorted(range(len(scores)), key=lambda index: (-float(scores[index]), self.documents[index].global_id))
        if allowed is not None:
            allowed_set = set(allowed)
            order = [index for index in order if index in allowed_set]
        self._last_dense_scores = scores
        return order

    def _bm25_order(self, query: str, allowed: Sequence[int] | None) -> list[int]:
        tokens = tokenize(query) if query and query.strip() else []
        if tokens and tokens != ["_empty"]:
            scores = np.asarray(self._bm25.get_scores(tokens), dtype=np.float64)
        else:
            scores = np.zeros(len(self.documents), dtype=np.float64)
        self._last_bm25_scores = scores
        indices = range(len(scores)) if allowed is None else allowed
        return sorted(indices, key=lambda index: (-float(scores[index]), self.documents[index].global_id))

    def prepare_query(self, vector: np.ndarray) -> None:
        self._query_vector = np.asarray(vector, dtype=np.float32)

    _query_vector: np.ndarray | None = None
    _last_dense_scores: np.ndarray | None = None
    _last_bm25_scores: np.ndarray | None = None

    def _dense_score_by_index(self, index: int) -> float:
        if self._last_dense_scores is None:
            return 0.0
        return float(self._last_dense_scores[index])

    def _bm25_score_by_index(self, index: int) -> float:
        if self._last_bm25_scores is None:
            return 0.0
        return float(self._last_bm25_scores[index])

    def _dense_score(self, query: str, index: int) -> float:
        return self._dense_score_by_index(index)


def extract_features(hop: Mapping[str, Any]) -> dict[str, float | int | None]:
    """Eight proposed features from one first-hop trace. Gold fields are ignored."""
    generation = hop.get("generation") or {}
    dense_ids = hop.get("dense_ids") or []
    bm25_ids = hop.get("bm25_ids") or []
    dense_top2 = hop.get("dense_scores_top2") or []
    retrieved = hop.get("retrieved") or []
    question = hop.get("question") or ""
    answer = (generation.get("parsed_answer") or "") if generation else ""
    recalls = [
        token_recall(question, format_passage(item.get("title") or "", item.get("text") or ""))
        for item in retrieved
    ]
    occurrence, status = passage_answer_occurrence(answer, retrieved)
    dense_max = float(dense_top2[0]) if dense_top2 else None
    dense_margin = float(dense_top2[0] - dense_top2[1]) if len(dense_top2) >= 2 else None
    sufficiency = hop.get("evidence_sufficiency") or {}
    return {
        "generation_mean_logprob": generation.get("mean_answer_logprob"),
        "generation_min_logprob": generation.get("min_answer_logprob"),
        "dense_max_score": dense_max,
        "dense_score_margin": dense_margin,
        "retriever_agreement": retriever_agreement(dense_ids, bm25_ids, 3),
        "answer_occurrence": occurrence,
        "answer_occurrence_status": status,
        "question_token_recall": max(recalls) if recalls else None,
        "evidence_sufficiency_score": sufficiency.get("score"),
        "answer_characters": len(answer),
        "generated_tokens": generation.get("generated_tokens"),
    }


def gold_span_present(answer: str, passages: Sequence[Mapping[str, str]]) -> bool:
    visible = [format_passage(item.get("title") or "", item.get("text") or "") for item in passages]
    return any(contains_token_span(answer, text) for text in visible)


def prompt_identity() -> dict[str, str]:
    return {
        "reader_prompt": "reader_v2",
        "render_version": RENDER_VERSION,
        "reformulation_prompt": REFORMULATION_PROMPT_VERSION,
        "sufficiency_prompt": SUFFICIENCY_PROMPT_VERSION,
        "reformulation_system": REFORMULATION_SYSTEM,
        "sufficiency_system": SUFFICIENCY_SYSTEM,
    }
