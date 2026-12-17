"""Candidate-restricted retrieval for one MuSiQue question.

The corpus is the paragraph list supplied with that question, not Wikipedia.
BM25 and exact cosine similarity are both practical at that scale. Hybrid
retrieval uses reciprocal rank fusion (Cormack, Clarke, and Buettcher, 2009).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from src.passages import format_passage

TOKEN_PATTERN = re.compile(r"[a-z0-9]+", re.IGNORECASE)
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def tokenize(text: str) -> list[str]:
    tokens = TOKEN_PATTERN.findall((text or "").lower())
    return tokens or ["_empty"]


@dataclass
class RetrievedPassage:
    idx: int
    title: str
    text: str
    score: float
    rank: int
    method: str

    def as_prompt_passage(self) -> dict[str, str]:
        return {"idx": str(self.idx), "title": self.title, "text": self.text}

    def as_dict(self) -> dict[str, Any]:
        return {
            "idx": self.idx,
            "title": self.title,
            "text": self.text,
            "score": self.score,
            "rank": self.rank,
            "method": self.method,
        }


@dataclass
class ScoredQuestion:
    bm25_scores: dict[int, float]
    dense_scores: dict[int, float] | None
    bm25_order: list[int]
    dense_order: list[int] | None
    hybrid_order: list[int] | None
    paragraphs: list[dict[str, Any]]
    query: str

    def order_for(self, method: str) -> list[int]:
        if method == "bm25":
            return self.bm25_order
        if method == "dense":
            if self.dense_order is None:
                raise RuntimeError("Dense scores were not computed for this question.")
            return self.dense_order
        if method == "hybrid":
            if self.hybrid_order is None:
                raise RuntimeError("Hybrid scores require dense retrieval.")
            return self.hybrid_order
        raise ValueError(f"Unknown retrieval method: {method}")

    def top(self, method: str, depth: int) -> list[RetrievedPassage]:
        by_idx = {paragraph["idx"]: paragraph for paragraph in self.paragraphs}
        scores = {
            "bm25": self.bm25_scores,
            "dense": self.dense_scores or {},
            "hybrid": {idx: 0.0 for idx in self.order_for(method)},
        }[method]
        if method == "hybrid":
            scores = {idx: score for idx, score in _rrf_scores([self.bm25_order, self.dense_order or []]).items()}
        selected = []
        for rank, idx in enumerate(self.order_for(method)[:depth], start=1):
            paragraph = by_idx[idx]
            selected.append(
                RetrievedPassage(
                    idx=idx,
                    title=paragraph["title"],
                    text=paragraph["text"],
                    score=float(scores.get(idx, 0.0)),
                    rank=rank,
                    method=method,
                )
            )
        return selected


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = 60) -> list[int]:
    return [idx for idx, _score in sorted(_rrf_scores(rankings, k).items(), key=lambda item: (-item[1], item[0]))]


def _rrf_scores(rankings: Sequence[Sequence[int]], k: int = 60) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return scores


def _rank_scores(scores: Mapping[int, float]) -> list[int]:
    return sorted(scores, key=lambda idx: (-scores[idx], idx))


def embedding_cache_key(model_id: str, revision: str | None, text: str) -> str:
    """Key an embedding by model revision and the encoding settings, not only the text."""
    payload = "\n".join(
        [
            model_id,
            revision or "unpinned",
            "normalize_embeddings=true",
            f"query_prefix={BGE_QUERY_PREFIX}",
            text,
        ]
    )
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()
    safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_id)
    safe_revision = re.sub(r"[^A-Za-z0-9_.-]+", "_", revision or "unpinned")[:12]
    return f"{safe_model}__{safe_revision}__{digest}"


class EmbeddingCache:
    """A small numpy cache. Paragraph collections here are far too small for an ANN index."""

    def __init__(self, path) -> None:
        self.path = path
        self._vectors: dict[str, np.ndarray] = {}
        if path is not None and path.exists():
            loaded = np.load(path, allow_pickle=False)
            for key in loaded.files:
                self._vectors[key] = loaded[key]

    def get(self, key: str) -> np.ndarray | None:
        return self._vectors.get(key)

    def set(self, key: str, vector: np.ndarray) -> None:
        self._vectors[key] = np.asarray(vector, dtype=np.float32)

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.path, **self._vectors)


class DenseEncoder:
    def __init__(self, model_id: str, revision: str | None, device: str, cache_path) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_id = model_id
        self.model = SentenceTransformer(model_id, revision=revision, device=device)
        self.revision = revision or getattr(self.model, "model_card_data", None)
        self.cache = EmbeddingCache(cache_path)
        self._unsaved = 0
        self.resolved_revision = self._resolved_revision(revision)

    def _resolved_revision(self, requested: str | None) -> str:
        modules = getattr(self.model, "model_card_data", None)
        if isinstance(modules, dict) and modules.get("base_model_revision"):
            return str(modules["base_model_revision"])
        tokenizer = getattr(getattr(self.model, "tokenizer", None), "name_or_path", None)
        return requested or str(tokenizer or self.model_id)

    def encode(self, texts: Sequence[str], is_query: bool) -> np.ndarray:
        prepared = [BGE_QUERY_PREFIX + text if is_query else text for text in texts]
        keys = [self._key(text) for text in prepared]
        missing = [index for index, key in enumerate(keys) if key not in self.cache._vectors]
        if missing:
            encoded = self.model.encode(
                [prepared[index] for index in missing],
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            for index, vector in zip(missing, encoded):
                self.cache.set(keys[index], np.asarray(vector, dtype=np.float32))
            self._unsaved += len(missing)
            if self._unsaved >= 256:
                self.cache.save()
                self._unsaved = 0
        return np.vstack([self.cache.get(key) for key in keys])

    def flush(self) -> None:
        self.cache.save()
        self._unsaved = 0

    def _key(self, text: str) -> str:
        return embedding_cache_key(self.model_id, self.resolved_revision, text)


class QuestionRetriever:
    def __init__(
        self,
        dense: DenseEncoder | None = None,
        rrf_k: int = 60,
        include_title: bool = True,
    ) -> None:
        self.dense = dense
        self.rrf_k = rrf_k
        self.include_title = include_title

    def score(self, query: str, paragraphs: Sequence[Mapping[str, Any]]) -> ScoredQuestion:
        records = []
        for paragraph in paragraphs:
            records.append(
                {
                    "idx": int(paragraph["idx"]),
                    "title": paragraph.get("title") or "",
                    "text": paragraph.get("text") or paragraph.get("paragraph_text") or "",
                }
            )
        formatted = [
            format_passage(record["title"], record["text"]) if self.include_title else record["text"]
            for record in records
        ]
        tokenized = [tokenize(text) for text in formatted]
        bm25 = BM25Okapi(tokenized)
        query_tokens = TOKEN_PATTERN.findall((query or "").lower())
        if query_tokens:
            raw_scores = bm25.get_scores(query_tokens)
        else:
            raw_scores = np.zeros(len(records), dtype=np.float64)
        bm25_scores = {record["idx"]: float(score) for record, score in zip(records, raw_scores)}
        bm25_order = _rank_scores(bm25_scores)

        dense_scores = None
        dense_order = None
        hybrid_order = None
        if self.dense is not None:
            matrix = self.dense.encode(formatted, is_query=False)
            query_vector = self.dense.encode([query], is_query=True)[0]
            similarities = matrix @ query_vector
            dense_scores = {record["idx"]: float(score) for record, score in zip(records, similarities)}
            dense_order = _rank_scores(dense_scores)
            hybrid_order = reciprocal_rank_fusion([bm25_order, dense_order], k=self.rrf_k)
        return ScoredQuestion(
            bm25_scores=bm25_scores,
            dense_scores=dense_scores,
            bm25_order=bm25_order,
            dense_order=dense_order,
            hybrid_order=hybrid_order,
            paragraphs=records,
            query=query,
        )


def public_score_summary(scored: ScoredQuestion) -> dict[str, Any]:
    """Scores that a later uncertainty model may use. Gold labels are not included."""
    summary: dict[str, Any] = {
        "bm25_scores": scored.bm25_scores,
        "bm25_order": scored.bm25_order,
    }
    if scored.dense_scores is not None:
        summary["dense_scores"] = scored.dense_scores
        summary["dense_order"] = scored.dense_order
        summary["hybrid_order"] = scored.hybrid_order
    return summary
