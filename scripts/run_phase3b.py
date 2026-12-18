"""Conservative-reader development trajectories and one reranking recovery.

Hop 1 of the baseline reuses a saved sufficiency score when the query and the
shown passages match Phase 3. Held-out evaluation ids are rejected. The
reranker is not fine-tuned, and the reader still sees three passages.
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
from src.prompts import resolve_subquestion

OUT = REPO_ROOT / "artifacts" / "phase3b"
RERANKER_ID = "BAAI/bge-reranker-base"


def _phase3():
    spec = importlib.util.spec_from_file_location("run_phase3", REPO_ROOT / "scripts" / "run_phase3.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _phase3_hop1() -> dict[str, dict]:
    path = REPO_ROOT / "artifacts" / "phase3" / "phase3_predictions.jsonl"
    cached = {}
    if not path.exists():
        return cached
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("stage") != "development" or row.get("prompt_version") != "reader_v2_best_effort":
            continue
        hop = row["hops"][0]
        cached[row["question_id"]] = {
            "question": hop["question"],
            "ids": [item["global_id"] for item in hop["retrieved"]],
            "sufficiency": hop.get("evidence_sufficiency"),
        }
    return cached


def _load_reranker() -> tuple[object, dict]:
    from sentence_transformers import CrossEncoder

    started = time.perf_counter()
    model = CrossEncoder(RERANKER_ID, max_length=512, device="cpu")
    revision = getattr(getattr(model, "model", None), "config", None)
    name = getattr(getattr(model, "model", None), "name_or_path", RERANKER_ID)
    return model, {
        "model_id": RERANKER_ID,
        "name_or_path": name,
        "max_length": 512,
        "device": "cpu",
        "fine_tuned": False,
        "load_seconds": time.perf_counter() - started,
        "transformers_config": None if revision is None else getattr(revision, "name_or_path", None),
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


def _read(reader, cache: dict, query: str, passages: list[dict]) -> dict:
    key = _context_key(query, passages)
    if key in cache:
        return cache[key], True
    generation = reader.answer(query, [{"title": item["title"], "text": item["text"]} for item in passages])
    stored = generation.as_dict()
    cache[key] = stored
    return stored, False


def _sufficiency_for(reader, phase3, cache: dict, query: str, passages: list[dict], reused: dict | None) -> tuple[dict, bool]:
    key = _context_key(query, passages)
    if key in cache:
        return cache[key], True
    if reused and reused["question"] == query and reused["ids"] == [item["global_id"] for item in passages] and reused.get("sufficiency"):
        cache[key] = reused["sufficiency"]
        return reused["sufficiency"], True
    result = phase3._sufficiency(reader, query, passages)
    cache[key] = result
    return result, False


def _hop(query: str, passages: list[dict], dense_ids: list[str], bm25_ids: list[str], scores: list[float], generation: dict, sufficiency: dict) -> dict:
    hop = {
        "question": query,
        "retrieved": passages,
        "dense_ids": dense_ids,
        "bm25_ids": bm25_ids,
        "dense_scores_top2": scores,
        "generation": generation,
        "evidence_sufficiency": sufficiency,
    }
    hop["features_preview"] = extract_features(hop)
    hop["features_preview"]["sufficiency_logit"] = sufficiency_logit(sufficiency["yes_logprob"], sufficiency["no_logprob"])
    hop["prompt_text"] = generation.get("prompt_text") or ""
    return hop


def _finish(example, hops: list[dict], built: dict, phase3, terminated: bool, final: str) -> dict:
    evaluation = phase3._attach_eval(example, hops, built["by_hash"], built["documents"], terminated, final)
    state = bridge_usability(
        hops[0]["generation"].get("parsed_answer"),
        bool(hops[0]["generation"].get("parse_ok")),
        bool(hops[0]["generation"].get("truncated")),
    )
    evaluation["hop1_bridge_state"] = state
    evaluation["hop1_abstained_or_unusable"] = state != "valid"
    return evaluation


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
        cache_path=cache_dir / f"phase3b_query_{built['corpus_id']}.npz",
    )
    reader = phase3._load_reader(config)
    reader.prompt_version = "reader_v2"
    reranker, reranker_info = _load_reranker()
    examples = load_examples_by_ids(train, set(development_ids))
    prior = _phase3_hop1()
    OUT.mkdir(parents=True, exist_ok=True)
    baseline_path = OUT / "phase3b_baseline_predictions.jsonl"
    recovery_path = OUT / "phase3b_recovery_predictions.jsonl"
    done_baseline = {json.loads(line)["question_id"] for line in baseline_path.read_text(encoding="utf-8").splitlines() if line.strip()} if baseline_path.exists() else set()
    done_recovery = {json.loads(line)["question_id"] for line in recovery_path.read_text(encoding="utf-8").splitlines() if line.strip()} if recovery_path.exists() else set()
    generation_cache = {}
    sufficiency_cache = {}
    stats = {"reader_calls": 0, "reader_reused": 0, "sufficiency_calls": 0, "sufficiency_reused": 0, "rerank_seconds": 0.0, "reader_seconds": 0.0}
    started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for question_id in development_ids:
        if question_id in done_baseline and question_id in done_recovery:
            continue
        example = examples[question_id]
        view = example.inference_view()
        first = resolve_subquestion(view["subquestions"][0], {})
        found = index.search(first, depth=10, query_vector=encoder.encode([first], is_query=True)[0])
        baseline_passages = found["dense"][:3]
        generation, reused = _read(reader, generation_cache, first, baseline_passages)
        stats["reader_reused" if reused else "reader_calls"] += 1
        if not reused:
            stats["reader_seconds"] += float(generation.get("seconds") or 0)
        sufficiency, reused_s = _sufficiency_for(reader, phase3, sufficiency_cache, first, baseline_passages, prior.get(question_id))
        stats["sufficiency_reused" if reused_s else "sufficiency_calls"] += 1
        state = bridge_usability(generation.get("parsed_answer"), bool(generation.get("parse_ok")), bool(generation.get("truncated")))
        hops = [_hop(first, baseline_passages, found["dense_ids"][:3], found["bm25_ids"][:3], found["dense_scores_top2"], generation, sufficiency)]
        hops[0]["hop"] = 1
        terminated = state != "valid"
        final = generation.get("parsed_answer") if not terminated else "insufficient evidence"
        if not terminated:
            second = resolve_subquestion(view["subquestions"][1], {1: generation["parsed_answer"]})
            second_found = index.search(second, depth=3, query_vector=encoder.encode([second], is_query=True)[0])
            generation2, reused2 = _read(reader, generation_cache, second, second_found["dense"])
            stats["reader_reused" if reused2 else "reader_calls"] += 1
            if not reused2:
                stats["reader_seconds"] += float(generation2.get("seconds") or 0)
            sufficiency2, reused_s2 = _sufficiency_for(reader, phase3, sufficiency_cache, second, second_found["dense"], None)
            stats["sufficiency_reused" if reused_s2 else "sufficiency_calls"] += 1
            hop2 = _hop(second, second_found["dense"], second_found["dense_ids"], second_found["bm25_ids"], second_found["dense_scores_top2"], generation2, sufficiency2)
            hop2["hop"] = 2
            hops.append(hop2)
            final = generation2.get("parsed_answer") or ""
        if question_id not in done_baseline:
            record = {
                "phase3b_schema": 1,
                "trajectory": "R0",
                "question_id": question_id,
                "prompt_version": "reader_v2",
                "corpus_id": built["corpus_id"],
                "retrieval": "bge_top3",
                "terminated": terminated,
                "final_prediction": final,
                "hops": hops,
            }
            record["evaluation"] = _finish(example, hops, built, phase3, terminated, final)
            append_jsonl(baseline_path, record)
        pool = _pool(found)
        reranked, rerank_seconds = _rerank(reranker, first, pool)
        stats["rerank_seconds"] += rerank_seconds
        same_context = [item["global_id"] for item in reranked] == [item["global_id"] for item in baseline_passages]
        if same_context:
            recovery_generation, recovery_sufficiency = generation, sufficiency
            stats["reader_reused"] += 1
            stats["sufficiency_reused"] += 1
        else:
            recovery_generation, reused_r = _read(reader, generation_cache, first, reranked)
            stats["reader_reused" if reused_r else "reader_calls"] += 1
            if not reused_r:
                stats["reader_seconds"] += float(recovery_generation.get("seconds") or 0)
            recovery_sufficiency, reused_rs = _sufficiency_for(reader, phase3, sufficiency_cache, first, reranked, None)
            stats["sufficiency_reused" if reused_rs else "sufficiency_calls"] += 1
        recovery_state = bridge_usability(
            recovery_generation.get("parsed_answer"), bool(recovery_generation.get("parse_ok")), bool(recovery_generation.get("truncated"))
        )
        shown_ids = [item["global_id"] for item in reranked]
        recovery_hops = [
            _hop(first, reranked, shown_ids, found["bm25_ids"][:3], [float(item.get("score") or 0) for item in reranked[:2]], recovery_generation, recovery_sufficiency)
        ]
        recovery_hops[0]["hop"] = 1
        recovery_hops[0]["candidate_pool_ids"] = [item["global_id"] for item in pool]
        recovery_hops[0]["same_context_as_baseline"] = same_context
        recovery_terminated = recovery_state != "valid"
        recovery_final = recovery_generation.get("parsed_answer") if not recovery_terminated else "insufficient evidence"
        if not recovery_terminated:
            second = resolve_subquestion(view["subquestions"][1], {1: recovery_generation["parsed_answer"]})
            second_found = index.search(second, depth=3, query_vector=encoder.encode([second], is_query=True)[0])
            generation2, reused2 = _read(reader, generation_cache, second, second_found["dense"])
            stats["reader_reused" if reused2 else "reader_calls"] += 1
            if not reused2:
                stats["reader_seconds"] += float(generation2.get("seconds") or 0)
            sufficiency2, reused_s2 = _sufficiency_for(reader, phase3, sufficiency_cache, second, second_found["dense"], None)
            stats["sufficiency_reused" if reused_s2 else "sufficiency_calls"] += 1
            hop2 = _hop(second, second_found["dense"], second_found["dense_ids"], second_found["bm25_ids"], second_found["dense_scores_top2"], generation2, sufficiency2)
            hop2["hop"] = 2
            recovery_hops.append(hop2)
            recovery_final = generation2.get("parsed_answer") or ""
        if question_id not in done_recovery:
            record = {
                "phase3b_schema": 1,
                "trajectory": "R1",
                "question_id": question_id,
                "prompt_version": "reader_v2",
                "corpus_id": built["corpus_id"],
                "retrieval": "bge10_bm25_10_rerank_top3",
                "reranker": reranker_info,
                "terminated": recovery_terminated,
                "final_prediction": recovery_final,
                "hops": recovery_hops,
            }
            record["evaluation"] = _finish(example, recovery_hops, built, phase3, recovery_terminated, recovery_final)
            references = [example.answer, *example.answer_aliases]
            record["evaluation"]["final_exact_match"] = exact_match(recovery_final, references)
            record["evaluation"]["final_token_f1"] = token_f1(recovery_final, references)
            append_jsonl(recovery_path, record)
        print(question_id, "bridge", state, "recovery", recovery_state, "same", int(same_context), flush=True)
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
    dump_json(OUT / "phase3b_run_manifest.json", manifest_out)
    print("PHASE3B_REMOTE_DONE", flush=True)


if __name__ == "__main__":
    run()
