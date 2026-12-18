"""Phase 2d dataset-wide retrieval diagnostic. Does not load the reader.

The corpus is the MuSiQue-Ans training file only. The official validation file
holds the held-out evaluation questions, so its paragraphs are not indexed.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import configure_cache_env, dump_json, load_config, resolve_data_dir, set_seeds
from src.corpus import passage_hash
from src.data import answer_type, eligibility_reason, iter_examples, load_examples_by_ids
from src.passages import format_passage
from src.phase2d import (
    BOOTSTRAP_SEED,
    add_document,
    constituent_ids_from_question_id,
    hop_metrics,
    hop_transitions,
    paired_bootstrap,
    gold_bridge_queries,
    question_mean_recall,
    rank_in_subset,
    select_diagnostic_ids,
)
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

OUT = REPO_ROOT / "artifacts" / "phase2d"
PINNED_DENSE = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"


def _fingerprint(documents: list[dict]) -> str:
    digest = hashlib.sha256()
    for document in documents:
        digest.update(document["global_id"].encode("utf-8"))
        digest.update(b"\t")
        digest.update(document["content_hash"].encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()[:16]


def build_training_corpus(train_path: Path, manifest: dict) -> dict:
    started = time.perf_counter()
    reserved = {
        split: set(manifest["splits"][split]["ids"])
        for split in ("pilot", "calibration", "development", "evaluation")
    }
    phase2c_ids = reserved["pilot"] | reserved["calibration"] | reserved["development"]
    documents: list[dict] = []
    by_hash: dict[str, int] = {}
    phase2c_hashes: set[str] = set()
    candidates = []
    n_before = 0
    n_questions = 0
    shapes = Counter()
    for example in iter_examples(train_path):
        n_questions += 1
        shapes[example.shape] += 1
        rows = []
        for paragraph in sorted(example.paragraphs, key=lambda item: item.idx):
            n_before += 1
            row = add_document(documents, by_hash, paragraph.title, paragraph.text)
            rows.append(row)
            if example.id in phase2c_ids:
                phase2c_hashes.add(documents[row]["content_hash"])
        if eligibility_reason(example) is None:
            constituents = constituent_ids_from_question_id(example.id)
            constituents.update(step.source_id for step in example.decomposition)
            candidates.append(
                {
                    "question_id": example.id,
                    "answer_type": answer_type(example.answer),
                    "constituents": constituents,
                }
            )
    reserved_constituents = set()
    for split in reserved:
        for question_id in reserved[split]:
            reserved_constituents |= constituent_ids_from_question_id(question_id)
    reserved_ids = set().union(*reserved.values())
    diagnostic_ids = select_diagnostic_ids(candidates, reserved_ids, reserved_constituents)
    by_candidate = {row["question_id"]: row for row in candidates}
    diagnostic_rows = []
    for question_id in diagnostic_ids:
        row = by_candidate[question_id]
        diagnostic_rows.append(
            {
                "question_id": question_id,
                "answer_type": row["answer_type"],
                "constituent_overlap_with_reserved": not reserved_constituents.isdisjoint(row["constituents"]),
            }
        )
    phase2c_rows = [index for index, document in enumerate(documents) if document["content_hash"] in phase2c_hashes]
    return {
        "documents": documents,
        "by_hash": by_hash,
        "n_before": n_before,
        "n_questions": n_questions,
        "shapes": dict(shapes),
        "n_eligible_pool": len(candidates),
        "diagnostic_ids": diagnostic_ids,
        "diagnostic_rows": diagnostic_rows,
        "n_zero_overlap_eligible": sum(
            1
            for row in candidates
            if row["question_id"] not in reserved_ids and reserved_constituents.isdisjoint(row["constituents"])
        ),
        "phase2c_rows": np.asarray(phase2c_rows, dtype=np.int64),
        "build_seconds": time.perf_counter() - started,
        "corpus_id": _fingerprint(documents),
        "reserved_question_ids": {split: sorted(ids) for split, ids in reserved.items()},
    }


def _load_encoder(model_id: str, revision: str, device: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_id, revision=revision, device=device)


def _encode_documents(model, documents: list[dict], matrix_path: Path) -> tuple[np.ndarray, float]:
    """Encode documents in chunks and checkpoint the matrix so a rerun can resume."""
    progress_path = matrix_path.with_suffix(".progress.json")
    if matrix_path.exists() and progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        matrix = np.load(matrix_path, mmap_mode="r")
        if matrix.shape[0] == len(documents) and progress.get("n_done") == len(documents):
            print("loaded embeddings", matrix.shape, flush=True)
            copied = np.asarray(matrix)
            del matrix
            return copied, 0.0
        del matrix
    started = time.perf_counter()
    matrix_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = None
    done = 0
    if matrix_path.exists() and progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        existing = np.load(matrix_path, mmap_mode="r+")
        if existing.shape[0] == len(documents) and 0 < int(progress.get("n_done", 0)) < len(documents):
            matrix = existing
            done = int(progress["n_done"])
            print("resuming embeddings at", done, flush=True)
    for start in range(done, len(documents), 2048):
        batch = documents[start : start + 2048]
        texts = [format_passage(document["title"], document["text"]) for document in batch]
        encoded = np.asarray(
            model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True),
            dtype=np.float32,
        )
        if matrix is None:
            matrix = np.lib.format.open_memmap(matrix_path, mode="w+", dtype=np.float32, shape=(len(documents), encoded.shape[1]))
        matrix[start : start + len(batch)] = encoded
        matrix.flush()
        done = start + len(batch)
        progress_path.write_text(json.dumps({"n_done": done, "n_total": len(documents)}), encoding="utf-8")
        print("encoded", done, "/", len(documents), flush=True)
    seconds = time.perf_counter() - started
    print("encoded", matrix.shape, "seconds", round(seconds, 1), flush=True)
    return np.asarray(matrix), seconds


def _encode_queries(model, queries: list[str]) -> np.ndarray:
    vectors = model.encode(
        [BGE_QUERY_PREFIX + query for query in queries],
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return np.asarray(vectors, dtype=np.float32)


def _load_generated_bridges() -> dict[str, str | None]:
    """Hop-2 queries already produced by Phase 2c condition B. This is not a new reader run."""
    sidecar = OUT / "pilot_generated_bridges.json"
    predictions = REPO_ROOT / "artifacts" / "phase2c" / "phase2c_predictions.jsonl"
    if predictions.exists():
        found = _generated_hop2(predictions)
        dump_json(sidecar, found)
        return found
    if sidecar.exists():
        return json.loads(sidecar.read_text(encoding="utf-8"))
    return {}


def _generated_hop2(path: Path) -> dict[str, str | None]:
    found = {}
    if not path.exists():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("condition") != "B":
            continue
        hops = row.get("hops") or []
        found[row["question_id"]] = hops[1]["question"] if len(hops) > 1 else None
    return found


def _summarize(rows: list[dict], sample: str, condition: str, query_type: str) -> dict:
    chosen = [row for row in rows if row["sample"] == sample and row["condition"] == condition and row["query_type"] == query_type]
    if not chosen:
        return {"n_hops": 0}

    def mean(field: str, hop: int | None = None) -> float | None:
        values = [
            row[field]
            for row in chosen
            if (hop is None or row["hop"] == hop) and row[field] is not None and row[field] != ""
        ]
        if not values:
            return None
        return float(sum(values) / len(values))

    by_question = defaultdict(list)
    for row in chosen:
        by_question[row["question_id"]].append(row)
    both = 0
    for group in by_question.values():
        if len(group) == 2 and all(item["recall_at_3"] == 1 for item in group):
            both += 1
    return {
        "n_questions": len(by_question),
        "n_hops": len(chosen),
        "recall_at_3": mean("recall_at_3"),
        "recall_at_3_hop1": mean("recall_at_3", 1),
        "recall_at_3_hop2": mean("recall_at_3", 2),
        "failure_rate_at_3": None if mean("recall_at_3") is None else 1.0 - mean("recall_at_3"),
        "mean_recall_across_hops": mean("recall_at_3"),
        "both_supports_at_3": both / len(by_question) if by_question else None,
        "recall_at_1": mean("recall_at_1"),
        "recall_at_10": mean("recall_at_10"),
        "mrr_at_10": mean("rr_at_10"),
        "mean_top1": mean("top1_score"),
        "mean_margin": mean("margin"),
        "coverage_rate": mean("coverage"),
        "ranking_failure_rate": mean("ranking_failure"),
        "coverage_failure_rate": mean("coverage_failure"),
        "support_rank_distribution": dict(Counter(_rank_bucket(row.get("support_rank")) for row in chosen)),
    }


def _rank_bucket(rank) -> str:
    if rank in ("", None):
        return "uncovered"
    rank = int(rank)
    if rank <= 3:
        return str(rank)
    if rank <= 10:
        return "4_to_10"
    return "beyond_10"


def _question_recall(rows: list[dict], sample: str, condition: str, hop: int | None, query_type: str = "gold_bridge") -> dict[str, float]:
    grouped = defaultdict(list)
    for row in rows:
        if row["sample"] != sample or row["condition"] != condition or row["query_type"] != query_type:
            continue
        if hop is not None and row["hop"] != hop:
            continue
        grouped[row["question_id"]].append(row["recall_at_3"])
    return {question_id: question_mean_recall(values) for question_id, values in grouped.items()}


def _pair(rows: list[dict], sample: str, left: str, right: str, hop: int | None) -> dict:
    sample_rows = [row for row in rows if row["sample"] == sample and row["query_type"] == "gold_bridge"]
    ids = sorted({row["question_id"] for row in sample_rows})
    left_map = _question_recall(rows, sample, left, hop)
    right_map = _question_recall(rows, sample, right, hop)
    stats = paired_bootstrap(ids, left_map, right_map, seed=BOOTSTRAP_SEED, draws=5000)
    index = {(row["question_id"], row["hop"], row["condition"]): row["recall_at_3"] for row in sample_rows}
    left_hits = []
    right_hits = []
    for question_id, hop_id, condition in index:
        if condition != left:
            continue
        if hop is not None and hop_id != hop:
            continue
        key = (question_id, hop_id, right)
        if key not in index:
            continue
        left_hits.append(index[(question_id, hop_id, left)])
        right_hits.append(index[key])
    stats["hop_transitions"] = hop_transitions(left_hits, right_hits)
    stats["comparison"] = f"{left}_to_{right}"
    stats["hop"] = "both" if hop is None else hop
    return stats


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true", help="Build the corpus and diagnostic sample, then stop before encoding.")
    args = parser.parse_args()
    started = time.perf_counter()
    cache = configure_cache_env()
    config = load_config("configs/base.yaml")
    set_seeds(int(config["seed"]))
    if config["retrieval"]["dense_revision"] != PINNED_DENSE:
        raise SystemExit("Dense revision is not the pinned BGE snapshot.")
    manifest = json.loads((REPO_ROOT / "artifacts" / "manifests" / "splits_v1.json").read_text(encoding="utf-8"))
    data_dir = resolve_data_dir()
    train = data_dir / config["dataset"]["train_file"]
    if not train.exists():
        from huggingface_hub import hf_hub_download

        hf_hub_download(
            repo_id=config["dataset"]["repo"],
            filename=config["dataset"]["train_file"],
            repo_type="dataset",
            revision=config["dataset"]["revision"],
            local_dir=str(data_dir),
        )
    validation = data_dir / config["dataset"]["validation_file"]
    if validation.exists():
        print("validation file is present and will not be read", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    _load_generated_bridges()
    built = build_training_corpus(train, manifest)
    documents = built["documents"]
    print(
        "corpus",
        built["n_before"],
        "->",
        len(documents),
        built["corpus_id"],
        "phase2c_rows",
        len(built["phase2c_rows"]),
        "diagnostic",
        len(built["diagnostic_ids"]),
        "seconds",
        round(built["build_seconds"], 1),
        flush=True,
    )
    if len(built["phase2c_rows"]) != 7019:
        print("warning: phase2c unique rows", len(built["phase2c_rows"]), "expected 7019", flush=True)
    dump_json(
        OUT / "diagnostic_sample.json",
        {
            "seed": BOOTSTRAP_SEED,
            "size": len(built["diagnostic_ids"]),
            "ids": built["diagnostic_ids"],
            "questions": built["diagnostic_rows"],
            "n_zero_overlap_eligible": built["n_zero_overlap_eligible"],
            "n_with_constituent_overlap": sum(row["constituent_overlap_with_reserved"] for row in built["diagnostic_rows"]),
            "rule": "eligible 2-hop, reserved ids excluded, zero constituent overlap first, answer-type largest remainder",
        },
    )
    if args.prepare_only:
        dump_json(
            OUT / "phase2d_prepare.json",
            {
                "n_paragraphs_before_dedup": built["n_before"],
                "n_unique_paragraphs": len(documents),
                "corpus_id": built["corpus_id"],
                "n_phase2c_rows": int(len(built["phase2c_rows"])),
                "n_diagnostic": len(built["diagnostic_ids"]),
                "n_training_questions_scanned": built["n_questions"],
                "shape_counts": built["shapes"],
                "n_eligible_twohop_pool": built["n_eligible_pool"],
                "validation_file_used": False,
                "build_seconds": built["build_seconds"],
            },
        )
        print("prepare only", flush=True)
        return

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    matrix_path = cache / f"phase2d_{built['corpus_id']}.npy"
    corpus_path = cache / f"phase2d_{built['corpus_id']}_docs.jsonl"
    if not corpus_path.exists():
        with corpus_path.open("w", encoding="utf-8") as handle:
            for document in documents:
                handle.write(
                    json.dumps(
                        {
                            "global_id": document["global_id"],
                            "title": document["title"],
                            "text": document["text"],
                            "content_hash": document["content_hash"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    np.save(cache / f"phase2d_{built['corpus_id']}_phase2c_rows.npy", built["phase2c_rows"])
    encoder = _load_encoder(config["retrieval"]["dense_model"], config["retrieval"]["dense_revision"], device)
    matrix, embed_seconds = _encode_documents(encoder, documents, matrix_path)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    samples = {
        "pilot": manifest["splits"]["pilot"]["ids"],
        "development": manifest["splits"]["development"]["ids"],
        "diagnostic": built["diagnostic_ids"],
    }
    wanted = set(samples["pilot"]) | set(samples["development"]) | set(samples["diagnostic"])
    examples = load_examples_by_ids(train, wanted)
    generated = _load_generated_bridges()
    jobs = []
    coverage_checks = []
    for sample, ids in samples.items():
        conditions = ("A", "D") if sample == "diagnostic" else ("A", "B", "D")
        for question_id in ids:
            example = examples[question_id]
            own_rows = []
            support_rows = {}
            local = {paragraph.idx: paragraph for paragraph in example.paragraphs}
            for paragraph in example.paragraphs:
                own_rows.append(built["by_hash"][passage_hash(paragraph.title, paragraph.text)])
            bridges = gold_bridge_queries(example)
            for hop, _query, gold_local in bridges:
                paragraph = local[gold_local[0]]
                support_rows[hop] = built["by_hash"][passage_hash(paragraph.title, paragraph.text)]
            kind = answer_type(example.answer)
            for hop, query, _gold in bridges:
                jobs.append(
                    {
                        "sample": sample,
                        "question_id": question_id,
                        "answer_type": kind,
                        "hop": hop,
                        "query": query,
                        "query_type": "gold_bridge",
                        "conditions": conditions,
                        "own_rows": own_rows,
                        "support_row": support_rows[hop],
                    }
                )
            if sample == "pilot":
                jobs.append(
                    {
                        "sample": sample,
                        "question_id": question_id,
                        "answer_type": kind,
                        "hop": 2,
                        "query": generated.get(question_id),
                        "query_type": "fixed_generated_bridge",
                        "conditions": ("D",),
                        "own_rows": own_rows,
                        "support_row": support_rows[2],
                    }
                )
            covered = all(row is not None for row in support_rows.values())
            coverage_checks.append({"question_id": question_id, "sample": sample, "both_supports_indexed": covered})

    unique_queries = []
    query_index = {}
    for job in jobs:
        if not job["query"]:
            continue
        if job["query"] not in query_index:
            query_index[job["query"]] = len(unique_queries)
            unique_queries.append(job["query"])
    query_started = time.perf_counter()
    vectors = _encode_queries(encoder, unique_queries)
    del encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("queries", len(unique_queries), "seconds", round(time.perf_counter() - query_started, 1), flush=True)
    matrix_device = torch.from_numpy(matrix).to(device) if device == "cuda" else None

    traces_path = OUT / "phase2d_retrieval_traces.jsonl"
    csv_path = OUT / "phase2d_question_metrics.csv"
    metric_rows = []
    subsets = {
        "A": None,
        "B": built["phase2c_rows"],
        "D": None,
    }
    with traces_path.open("w", encoding="utf-8") as trace_handle, csv_path.open("w", encoding="utf-8", newline="") as csv_handle:
        fields = [
            "question_id",
            "sample",
            "answer_type",
            "hop",
            "query_type",
            "condition",
            "status",
            "coverage",
            "coverage_failure",
            "ranking_failure",
            "support_rank",
            "recall_at_1",
            "recall_at_3",
            "recall_at_10",
            "rr_at_10",
            "top1_score",
            "margin",
            "support_global_id",
        ]
        writer = csv.DictWriter(csv_handle, fieldnames=fields)
        writer.writeheader()
        for job in jobs:
            if not job["query"]:
                record = {
                    "question_id": job["question_id"],
                    "sample": job["sample"],
                    "answer_type": job["answer_type"],
                    "hop": job["hop"],
                    "query_type": job["query_type"],
                    "condition": "D",
                    "status": "missing_generated_bridge",
                    "coverage": "",
                    "coverage_failure": "",
                    "ranking_failure": "",
                    "support_rank": "",
                    "recall_at_1": "",
                    "recall_at_3": "",
                    "recall_at_10": "",
                    "rr_at_10": "",
                    "top1_score": "",
                    "margin": "",
                    "support_global_id": documents[job["support_row"]]["global_id"],
                }
                writer.writerow(record)
                trace_handle.write(json.dumps({"question_id": job["question_id"], "sample": job["sample"], "hop": 2, "query_type": "fixed_generated_bridge", "condition": "D", "status": "missing_generated_bridge"}) + "\n")
                continue
            if matrix_device is not None:
                query_vector = torch.from_numpy(vectors[query_index[job["query"]]]).to(device)
                scores = (matrix_device @ query_vector).detach().float().cpu().numpy()
            else:
                scores = matrix @ vectors[query_index[job["query"]]]
            support = documents[job["support_row"]]
            for condition in job["conditions"]:
                if condition == "A":
                    subset = np.asarray(sorted(set(job["own_rows"])), dtype=np.int64)
                elif condition == "B":
                    subset = subsets["B"]
                else:
                    subset = None
                ranked = rank_in_subset(scores, subset, job["support_row"])
                metrics = hop_metrics(ranked["rank"], ranked["coverage"])
                top = []
                for row_index, score in zip(ranked["top_rows"], ranked["top_scores"]):
                    document = documents[row_index]
                    top.append(
                        {
                            "global_id": document["global_id"],
                            "title": document["title"],
                            "text": document["text"],
                            "score": score,
                        }
                    )
                trace = {
                    "question_id": job["question_id"],
                    "sample": job["sample"],
                    "hop": job["hop"],
                    "query_type": job["query_type"],
                    "query": job["query"],
                    "condition": condition,
                    "coverage": ranked["coverage"],
                    "support_global_id": support["global_id"],
                    "support_title": support["title"],
                    "support_rank": ranked["rank"],
                    "top10": top,
                    **metrics,
                }
                trace_handle.write(json.dumps(trace) + "\n")
                flat = {
                    "question_id": job["question_id"],
                    "sample": job["sample"],
                    "answer_type": job["answer_type"],
                    "hop": job["hop"],
                    "query_type": job["query_type"],
                    "condition": condition,
                    "status": "ok",
                    "coverage": int(metrics["coverage"]),
                    "coverage_failure": int(metrics["coverage_failure"]),
                    "ranking_failure": int(metrics["ranking_failure"]),
                    "support_rank": "" if metrics["support_rank"] is None else metrics["support_rank"],
                    "recall_at_1": metrics["recall_at_1"],
                    "recall_at_3": metrics["recall_at_3"],
                    "recall_at_10": metrics["recall_at_10"],
                    "rr_at_10": metrics["rr_at_10"],
                    "top1_score": "" if ranked["top1"] is None else ranked["top1"],
                    "margin": "" if ranked["margin"] is None else ranked["margin"],
                    "support_global_id": support["global_id"],
                }
                writer.writerow(flat)
                metric_rows.append({**flat, "top1_score": ranked["top1"], "margin": ranked["margin"], "recall_at_3": metrics["recall_at_3"]})
    # numeric fields for aggregation
    numeric_rows = []
    for row in metric_rows:
        if row.get("status") != "ok":
            continue
        copied = dict(row)
        for key in ("coverage", "coverage_failure", "ranking_failure", "recall_at_1", "recall_at_3", "recall_at_10", "rr_at_10"):
            copied[key] = float(copied[key])
        copied["top1_score"] = float(copied["top1_score"]) if copied["top1_score"] != "" else None
        copied["margin"] = float(copied["margin"]) if copied["margin"] != "" else None
        numeric_rows.append(copied)

    summaries = {}
    for sample in ("pilot", "development", "diagnostic", "pilot_development"):
        for condition in ("A", "B", "D"):
            if sample == "diagnostic" and condition == "B":
                continue
            chosen = numeric_rows
            label = sample
            if sample == "pilot_development":
                chosen = [row for row in numeric_rows if row["sample"] in {"pilot", "development"}]
                label = "pilot_development"
            else:
                chosen = [row for row in numeric_rows if row["sample"] == sample]
            # _summarize filters sample name, so retag combined rows
            tagged = []
            for row in chosen:
                tagged.append({**row, "sample": label})
            summaries[f"{label}_{condition}"] = _summarize(tagged, label, condition, "gold_bridge")
    generated_rows = [{**row, "sample": "pilot"} for row in numeric_rows if row["sample"] == "pilot" and row["query_type"] == "fixed_generated_bridge"]
    summaries["pilot_fixed_generated_bridge_D"] = _summarize(generated_rows, "pilot", "D", "fixed_generated_bridge")

    comparisons = {}
    sample_rows = {
        "pilot": [row for row in numeric_rows if row["sample"] == "pilot"],
        "development": [row for row in numeric_rows if row["sample"] == "development"],
        "diagnostic": [row for row in numeric_rows if row["sample"] == "diagnostic"],
        "pilot_development": [row for row in numeric_rows if row["sample"] in {"pilot", "development"}],
        "all_gold": [row for row in numeric_rows if row["query_type"] == "gold_bridge"],
    }
    for label, group in sample_rows.items():
        tagged = [{**row, "sample": label} for row in group if row["query_type"] == "gold_bridge"]
        pairs = [("A", "D")]
        if label in {"pilot", "development", "pilot_development"}:
            pairs.extend([("A", "B"), ("B", "D")])
        for left, right in pairs:
            for hop in (None, 1, 2):
                comparisons[f"{label}_{left}_to_{right}_hop{hop or 'both'}"] = _pair(tagged, label, left, right, hop)

    peak = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    manifest_out = {
        "dataset_repo": config["dataset"]["repo"],
        "dataset_revision": config["dataset"]["revision"],
        "source_splits": ["train"],
        "validation_file_used": False,
        "reason_validation_excluded": "The held-out evaluation questions are a subset of the official validation file. Unlabeled paragraphs from that file were not indexed.",
        "ircot_reference_paragraphs": 139416,
        "n_paragraphs_before_dedup": built["n_before"],
        "n_unique_paragraphs": len(documents),
        "corpus_id": built["corpus_id"],
        "embedding_shape": list(matrix.shape),
        "embedding_bytes": int(matrix.nbytes),
        "embedding_seconds": embed_seconds,
        "corpus_build_seconds": built["build_seconds"],
        "dense_model": config["retrieval"]["dense_model"],
        "dense_revision": config["retrieval"]["dense_revision"],
        "device": device,
        "gpu_name": gpu_name,
        "peak_gpu_bytes": peak,
        "n_phase2c_rows": int(len(built["phase2c_rows"])),
        "diagnostic_ids": built["diagnostic_ids"],
        "n_training_questions_scanned": built["n_questions"],
        "shape_counts": built["shapes"],
        "n_eligible_twohop_pool": built["n_eligible_pool"],
        "support_coverage": {
            "n": len(coverage_checks),
            "both_supports_indexed": sum(row["both_supports_indexed"] for row in coverage_checks),
        },
        "embedding_cache": str(matrix_path),
        "held_out_questions_loaded": False,
        "splits_manifest_modified": False,
    }
    dump_json(OUT / "phase2d_corpus_manifest.json", manifest_out)
    dump_json(
        OUT / "phase2d_metrics.json",
        {
            "summaries": summaries,
            "paired_comparisons": comparisons,
            "runtime_seconds": time.perf_counter() - started,
            "note": "Gold-bridge diagnostics. fixed_generated_bridge rows are in the CSV and traces and are not a new reader run.",
        },
    )
    print("done", round(time.perf_counter() - started, 1), "traces", traces_path, flush=True)


if __name__ == "__main__":
    main()
