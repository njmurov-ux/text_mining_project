"""Shared retrieval corpus for Phase 2c.

Documents are candidate paragraphs from the pilot, development, and calibration
splits. The held-out evaluation split is never read. Search objects do not
carry supporting-paragraph labels, provenance, or answers.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.data import Example, load_examples_by_ids
from src.evaluation import normalize_answer

CORPUS_SPLITS = ("pilot", "development", "calibration")


def passage_hash(title: str, text: str) -> str:
    payload = normalize_answer(title) + "\n" + normalize_answer(text)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


@dataclass
class CorpusDocument:
    global_id: str
    title: str
    text: str
    content_hash: str


@dataclass
class SharedCorpus:
    documents: list[CorpusDocument]
    provenance: list[dict[str, Any]]
    n_before: int
    n_after: int
    corpus_id: str
    pilot_support_missing: list[dict[str, Any]]
    splits: tuple[str, ...]
    build_seconds: float
    question_ids: dict[str, list[str]] = field(default_factory=dict)

    def search_view(self) -> list[dict[str, str]]:
        """Title and text only. Provenance is not included."""
        return [{"global_id": doc.global_id, "title": doc.title, "text": doc.text} for doc in self.documents]

    def as_summary(self) -> dict[str, Any]:
        return {
            "corpus_id": self.corpus_id,
            "splits": list(self.splits),
            "n_questions": {split: len(ids) for split, ids in self.question_ids.items()},
            "n_paragraphs_before_dedup": self.n_before,
            "n_paragraphs_after_dedup": self.n_after,
            "n_provenance_rows": len(self.provenance),
            "pilot_support_missing": self.pilot_support_missing,
            "build_seconds": self.build_seconds,
            "evaluation_split_used": False,
        }


def build_shared_corpus(manifest: Mapping[str, Any], data_dir: Path, config: Mapping[str, Any]) -> SharedCorpus:
    """Pool candidate paragraphs from the non-evaluation splits and deduplicate.

    Dedup keeps the first copy in split order pilot, development, calibration,
    then manifest question order, then paragraph index order.
    """
    started = time.perf_counter()
    if "evaluation" in CORPUS_SPLITS:
        raise RuntimeError("Evaluation ids are not part of the corpus definition.")
    by_split: dict[str, list[str]] = {}
    wanted: set[str] = set()
    for split in CORPUS_SPLITS:
        ids = list(manifest["splits"][split]["ids"])
        by_split[split] = ids
        wanted.update(ids)
        if manifest["splits"][split]["source"] != "train":
            raise RuntimeError(f"{split} is not in the training file; refusing to guess a second source.")
    filename = config["dataset"]["train_file"]
    found = load_examples_by_ids(data_dir / filename, wanted)
    documents: list[CorpusDocument] = []
    provenance: list[dict[str, Any]] = []
    by_hash: dict[str, str] = {}
    n_before = 0
    question_ids: dict[str, list[str]] = {}
    pilot_examples: list[Example] = []
    for split in CORPUS_SPLITS:
        examples = [found[question_id] for question_id in by_split[split]]
        question_ids[split] = [example.id for example in examples]
        if split == "pilot":
            pilot_examples = examples
        for example in examples:
            for paragraph in sorted(example.paragraphs, key=lambda item: item.idx):
                n_before += 1
                digest = passage_hash(paragraph.title, paragraph.text)
                global_id = by_hash.get(digest)
                if global_id is None:
                    global_id = f"g{len(documents) + 1:05d}"
                    by_hash[digest] = global_id
                    documents.append(
                        CorpusDocument(
                            global_id=global_id,
                            title=paragraph.title,
                            text=paragraph.text,
                            content_hash=digest,
                        )
                    )
                provenance.append(
                    {
                        "split": split,
                        "question_id": example.id,
                        "local_idx": paragraph.idx,
                        "global_id": global_id,
                        "content_hash": digest,
                        "is_supporting": bool(paragraph.is_supporting),
                    }
                )
    missing = []
    for example in pilot_examples:
        local = {paragraph.idx: paragraph for paragraph in example.paragraphs}
        for step in example.decomposition:
            paragraph = local.get(step.paragraph_support_idx)
            if paragraph is None:
                missing.append({"question_id": example.id, "hop": step.position, "reason": "support_idx_missing"})
                continue
            digest = passage_hash(paragraph.title, paragraph.text)
            if digest not in by_hash:
                missing.append({"question_id": example.id, "hop": step.position, "reason": "support_not_in_corpus"})
    identity = hashlib.sha256(
        "\n".join(f"{doc.global_id}\t{doc.content_hash}" for doc in documents).encode("utf-8")
    ).hexdigest()
    return SharedCorpus(
        documents=documents,
        provenance=provenance,
        n_before=n_before,
        n_after=len(documents),
        corpus_id=identity[:16],
        pilot_support_missing=missing,
        splits=CORPUS_SPLITS,
        build_seconds=time.perf_counter() - started,
        question_ids=question_ids,
    )


def write_provenance(path: Path, corpus: SharedCorpus) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in corpus.provenance:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def support_global_ids(corpus: SharedCorpus, question_id: str) -> dict[int, str]:
    """Map a question's local paragraph index to its global corpus id."""
    return {
        int(row["local_idx"]): row["global_id"]
        for row in corpus.provenance
        if row["question_id"] == question_id
    }


def question_global_ids(corpus: SharedCorpus, question_id: str) -> list[str]:
    rows = [row for row in corpus.provenance if row["question_id"] == question_id]
    rows.sort(key=lambda row: int(row["local_idx"]))
    return [row["global_id"] for row in rows]
