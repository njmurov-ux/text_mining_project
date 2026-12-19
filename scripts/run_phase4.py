"""Second-hop recovery branches for the Phase 4 trajectories.

R00 and R10 are reused from Phase 3b. This run keeps each trajectory's own
first-hop answer and second-hop query, then applies the existing reranker at
hop 2. Held-out evaluation ids are rejected.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import append_jsonl, configure_cache_env, dump_json, load_config, resolve_data_dir, set_seeds
from src.data import load_examples_by_ids
from src.evaluation import exact_match, token_f1
from src.passages import format_passage
from src.phase2c import extract_features
from src.phase3b import bridge_usability, sufficiency_logit
from src.phase4 import corrected_prompt_version, final_output_state

OUT = REPO_ROOT / "artifacts" / "phase4"
PHASE3B = REPO_ROOT / "artifacts" / "phase3b"
RERANKER_ID = "BAAI/bge-reranker-base"


def _phase3():
    spec = importlib.util.spec_from_file_location("run_phase3", REPO_ROOT / "scripts" / "run_phase3.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_jsonl(path: Path) -> dict[str, dict]:
    rows = {}
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["question_id"]] = row
    return rows


def _load_reranker() -> tuple[object, dict]:
    from sentence_transformers import CrossEncoder

    started = time.perf_counter()
    model = CrossEncoder(RERANKER_ID, max_length=512, device="cpu")
    return model, {
        "model_id": RERANKER_ID,
        "max_length": 512,
        "device": "cpu",
        "fine_tuned": False,
        "load_seconds": time.perf_counter() - started,
    }


def _rerank(model, query: str, candidates: list[dict]) -> tuple[list[dict], float]:
    started = time.perf_counter()
    pairs = [(query, format_passage(item["title"], item["text"])) for item in candidates]
    scores = np.asarray(model.predict(pairs, show_progress_bar=False), dtype=float)
    order = sorted(range(len(candidates)), key=lambda index: (-float(scores[index]), candidates[index]["global_id"]))
    chosen = []
    for rank, index in enumerate(order[:3], start=1):
        item = dict(candidates[index])
        item["reranker_score"] = float(scores[index])
        item["reranker_rank"] = rank
        chosen.append(item)
    return chosen, time.perf_counter() - started


def _pool(found: dict) -> list[dict]:
    ordered = []
    seen = set()
    for item in list(found["dense"]) + list(found["bm25"]):
        if item["global_id"] in seen:
            continue
        seen.add(item["global_id"])
        ordered.append(item)
    return ordered


def _context_key(query: str, passages: list[dict]) -> tuple:
    return (query, tuple(item["global_id"] for item in passages))


def _stamp(generation: dict) -> dict:
    stored = dict(generation)
    stored["prompt_version"] = corrected_prompt_version(stored) or stored.get("prompt_version")
    stored["final_output_state"] = final_output_state(stored)
    return stored


def run() -> None:
    phase3 = _phase3()
    cache_dir = configure_cache_env()
    config = load_config(REPO_ROOT / "configs" / "base.yaml")
    set_seeds(int(config["seed"]))
    manifest = json.loads((REPO_ROOT / "artifacts" / "manifests" / "splits_v1.json").read_text(encoding="utf-8"))
    development_ids = list(manifest["splits"]["development"]["ids"])
    banned = set(manifest["splits"]["evaluation"]["ids"])
    if set(development_ids) & banned:
        raise SystemExit("Development intersects the held-out evaluation ids.")
    baseline = _load_jsonl(PHASE3B / "phase3b_baseline_predictions.jsonl")
    recovery = _load_jsonl(PHASE3B / "phase3b_recovery_predictions.jsonl")
    if set(baseline) != set(development_ids) or set(recovery) != set(development_ids):
        raise SystemExit("Phase 3b trajectories do not cover the development ids.")
    data_dir = resolve_data_dir()
    train = data_dir / config["dataset"]["train_file"]
    validation = data_dir / config["dataset"]["validation_file"]
    if not train.exists() or not validation.exists():
        from huggingface_hub import hf_hub_download

        data_dir.mkdir(parents=True, exist_ok=True)
        for filename in (config["dataset"]["train_file"], config["dataset"]["validation_file"]):
            target = data_dir / filename
            if not target.exists():
                hf_hub_download(
                    repo_id=config["dataset"]["repo"],
                    filename=filename,
                    repo_type="dataset",
                    revision=config["dataset"]["revision"],
                    local_dir=str(data_dir),
                )
    built = phase3.build_frozen_corpus(train, validation)
    if built["corpus_id"] != "20e30986060724f3":
        raise SystemExit(f"Corpus fingerprint changed: {built['corpus_id']}")
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    matrix, embed_seconds, matrix_path = phase3.encode_corpus(
        built, cache_dir, config["retrieval"]["dense_model"], config["retrieval"]["dense_revision"], device
    )
    index = phase3._index(built, matrix)
    from src.retrieval import DenseEncoder

    encoder = DenseEncoder(
        config["retrieval"]["dense_model"],
        config["retrieval"]["dense_revision"],
        device=device,
        cache_path=cache_dir / f"phase4_query_{built['corpus_id']}.npz",
    )
    reader = phase3._load_reader(config)
    reader.prompt_version = "reader_v2"
    reranker, reranker_info = _load_reranker()
    examples = load_examples_by_ids(train, set(development_ids))
    OUT.mkdir(parents=True, exist_ok=True)
    paths = {
        "R01": OUT / "phase4_r01_predictions.jsonl",
        "R11": OUT / "phase4_r11_predictions.jsonl",
    }
    done = {name: set(_load_jsonl(path)) for name, path in paths.items()}
    generation_cache = {}
    sufficiency_cache = {}
    for source in (baseline, recovery):
        for record in source.values():
            for hop in record["hops"]:
                key = _context_key(hop["question"], hop["retrieved"])
                generation_cache[key] = hop["generation"]
                sufficiency_cache[key] = hop["evidence_sufficiency"]
    stats = {
        "reader_calls": 0,
        "reader_reused": 0,
        "sufficiency_calls": 0,
        "sufficiency_reused": 0,
        "rerank_calls": 0,
        "identical_hop2_contexts": 0,
        "reader_seconds": 0.0,
        "rerank_seconds": 0.0,
        "sufficiency_seconds": 0.0,
    }
    started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    sources = {"R01": baseline, "R11": recovery}
    for question_id in development_ids:
        example = examples[question_id]
        for trajectory, source in sources.items():
            if question_id in done[trajectory]:
                continue
            parent = source[question_id]
            hop1 = dict(parent["hops"][0])
            hop1["generation"] = _stamp(hop1["generation"])
            hops = [hop1]
            terminated = bool(parent.get("terminated")) or len(parent["hops"]) < 2
            final = parent["final_prediction"]
            recovery_meta = {"hop2_recovery_attempted": False}
            if not terminated:
                ordinary = parent["hops"][1]
                query = ordinary["question"]
                found = index.search(query, depth=10, query_vector=encoder.encode([query], is_query=True)[0])
                pool = _pool(found)
                reranked, rerank_seconds = _rerank(reranker, query, pool)
                stats["rerank_calls"] += 1
                stats["rerank_seconds"] += rerank_seconds
                ordinary_ids = [item["global_id"] for item in ordinary["retrieved"]]
                shown_ids = [item["global_id"] for item in reranked]
                same_context = shown_ids == ordinary_ids
                if same_context:
                    stats["identical_hop2_contexts"] += 1
                    generation = ordinary["generation"]
                    sufficiency = ordinary["evidence_sufficiency"]
                    stats["reader_reused"] += 1
                    stats["sufficiency_reused"] += 1
                    reader_seconds = 0.0
                    sufficiency_seconds = 0.0
                else:
                    key = _context_key(query, reranked)
                    if key in generation_cache:
                        generation = generation_cache[key]
                        stats["reader_reused"] += 1
                        reader_seconds = 0.0
                    else:
                        generated = reader.answer(query, [{"title": item["title"], "text": item["text"]} for item in reranked])
                        generation = generated.as_dict()
                        generation_cache[key] = generation
                        stats["reader_calls"] += 1
                        reader_seconds = float(generation.get("seconds") or 0)
                        stats["reader_seconds"] += reader_seconds
                    if key in sufficiency_cache:
                        sufficiency = sufficiency_cache[key]
                        stats["sufficiency_reused"] += 1
                        sufficiency_seconds = 0.0
                    else:
                        tick = time.perf_counter()
                        sufficiency = phase3._sufficiency(reader, query, reranked)
                        sufficiency_seconds = time.perf_counter() - tick
                        sufficiency_cache[key] = sufficiency
                        stats["sufficiency_calls"] += 1
                        stats["sufficiency_seconds"] += sufficiency_seconds
                generation = _stamp(generation)
                hop2 = {
                    "hop": 2,
                    "question": query,
                    "retrieved": reranked,
                    "dense_ids": shown_ids,
                    "ordinary_dense_ids": list(ordinary.get("dense_ids") or ordinary_ids),
                    "bm25_ids": found["bm25_ids"][:3],
                    "candidate_pool_ids": [item["global_id"] for item in pool],
                    "dense_scores_top2": [float(item.get("score") or 0) for item in reranked[:2]],
                    "generation": generation,
                    "evidence_sufficiency": sufficiency,
                    "prompt_text": generation.get("prompt_text") or "",
                    "same_context_as_ordinary": same_context,
                    "rerank_seconds": rerank_seconds,
                    "reader_seconds": reader_seconds,
                    "sufficiency_seconds": sufficiency_seconds,
                    "bridge_answer_from_hop1": hop1["generation"].get("parsed_answer"),
                }
                hop2["features_preview"] = extract_features(hop2)
                hop2["features_preview"]["sufficiency_logit"] = sufficiency_logit(
                    sufficiency["yes_logprob"], sufficiency["no_logprob"]
                )
                hops.append(hop2)
                final = generation.get("parsed_answer") or ""
                recovery_meta = {
                    "hop2_recovery_attempted": True,
                    "same_context_as_ordinary": same_context,
                    "ordinary_passage_ids": ordinary_ids,
                }
            record = {
                "phase4_schema": 1,
                "trajectory": trajectory,
                "question_id": question_id,
                "prompt_version": "reader_v2",
                "corpus_id": built["corpus_id"],
                "retrieval": "hop2_bge10_bm25_10_rerank_top3",
                "parent_trajectory": "R00" if trajectory == "R01" else "R10",
                "terminated": terminated,
                "final_prediction": final if not terminated else "insufficient evidence",
                "final_output_state": final_output_state(hops[-1]["generation"]),
                "hops": hops,
                **recovery_meta,
            }
            if terminated:
                record["final_prediction"] = "insufficient evidence"
            evaluation = phase3._attach_eval(example, hops, built["by_hash"], built["documents"], terminated, record["final_prediction"])
            state = bridge_usability(
                hops[0]["generation"].get("parsed_answer"),
                bool(hops[0]["generation"].get("parse_ok")),
                bool(hops[0]["generation"].get("truncated")),
            )
            evaluation["hop1_bridge_state"] = state
            evaluation["hop1_abstained_or_unusable"] = state != "valid"
            references = [example.answer, *example.answer_aliases]
            evaluation["final_exact_match"] = exact_match(record["final_prediction"], references)
            evaluation["final_token_f1"] = token_f1(record["final_prediction"], references)
            evaluation["final_output_state"] = record["final_output_state"]
            record["evaluation"] = evaluation
            append_jsonl(paths[trajectory], record)
            print(question_id, trajectory, "terminated", int(terminated), "same", int(recovery_meta.get("same_context_as_ordinary") or 0), flush=True)
    manifest_out = {
        "corpus_id": built["corpus_id"],
        "n_unique": len(built["documents"]),
        "embedding_seconds": embed_seconds,
        "embedding_cache": str(matrix_path),
        "reader_revision": reader.model_revision,
        "dense_revision": config["retrieval"]["dense_revision"],
        "reranker": reranker_info,
        "prompt_version": "reader_v2",
        "development_questions": len(development_ids),
        "held_out_questions_executed": False,
        "stats": stats,
        "seconds": time.perf_counter() - started,
    }
    if torch.cuda.is_available():
        manifest_out["peak_gpu_bytes"] = int(torch.cuda.max_memory_allocated())
        manifest_out["gpu_name"] = torch.cuda.get_device_name(0)
    dump_json(OUT / "phase4_run_manifest.json", manifest_out)
    print("PHASE4_REMOTE_DONE", flush=True)


if __name__ == "__main__":
    run()
