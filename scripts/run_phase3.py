"""Phase 3 corpus freeze, index check, and reader runs.

Stages:
  corpus   Build the frozen training-plus-validation paragraph index.
  verify   Gold-bridge recall on the Phase 2d diagnostic questions.
  prompts  Conservative versus best-effort on 100 diagnostic questions.
  generate Calibration and development trajectories for the selected prompt.

``generate`` refuses to run until artifacts/phase3/selected_prompt.json exists.
Held-out evaluation ids are rejected. The validation file contributes paragraph
title and text only.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import append_jsonl, configure_cache_env, dump_json, load_config, resolve_data_dir, set_seeds
from src.corpus import CorpusDocument, passage_hash
from src.data import iter_examples, load_examples_by_ids
from src.evaluation import exact_match, is_abstention, support_counts, token_f1
from src.generation import Reader
from src.passages import format_passage
from src.phase2c import extract_features, gold_span_present, sufficiency_messages, yes_no_score
from src.phase2d import add_document, gold_bridge_queries
from src.phase3 import (
    PHASE2D_CORPUS_ID,
    PHASE2D_UNIQUE,
    SELECTION_RULE,
    append_unlabeled_file,
    corpus_fingerprint,
    prompt_comparison_ids,
)
from src.pipeline import gold_leak_flags, usable_answer
from src.prompts import resolve_subquestion
from src.retrieval import BGE_QUERY_PREFIX, DenseEncoder

OUT = REPO_ROOT / "artifacts" / "phase3"
PINNED_READER = "cdbee75f17c01a7cc42f958dc650907174af0554"
PINNED_DENSE = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"


def build_frozen_corpus(train: Path, validation: Path) -> dict:
    started = time.perf_counter()
    documents: list[dict] = []
    by_hash: dict[str, int] = {}
    n_train_raw = 0
    for example in iter_examples(train):
        for paragraph in sorted(example.paragraphs, key=lambda item: item.idx):
            n_train_raw += 1
            add_document(documents, by_hash, paragraph.title, paragraph.text)
    prefix_n = len(documents)
    prefix_id = corpus_fingerprint(documents)
    n_validation_raw = append_unlabeled_file(documents, by_hash, validation)
    return {
        "documents": documents,
        "by_hash": by_hash,
        "n_train_raw": n_train_raw,
        "n_validation_raw": n_validation_raw,
        "prefix_n": prefix_n,
        "prefix_id": prefix_id,
        "prefix_matches_phase2d": prefix_n == PHASE2D_UNIQUE and prefix_id == PHASE2D_CORPUS_ID,
        "corpus_id": corpus_fingerprint(documents),
        "build_seconds": time.perf_counter() - started,
    }


def _encode_rows(model, documents: list[dict], matrix_path: Path, start_row: int, existing: np.ndarray | None) -> tuple[np.ndarray, float]:
    started = time.perf_counter()
    if existing is not None and start_row == len(documents):
        return existing, 0.0
    dim = 384 if existing is None else int(existing.shape[1])
    matrix = np.lib.format.open_memmap(matrix_path, mode="w+", dtype=np.float32, shape=(len(documents), dim))
    if existing is not None:
        matrix[: existing.shape[0]] = existing
        matrix.flush()
    done = 0 if existing is None else int(existing.shape[0])
    progress = matrix_path.with_suffix(".progress.json")
    for start in range(done, len(documents), 2048):
        batch = documents[start : start + 2048]
        texts = [format_passage(document["title"], document["text"]) for document in batch]
        encoded = np.asarray(
            model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True),
            dtype=np.float32,
        )
        if start == done and existing is None and encoded.shape[1] != dim:
            raise SystemExit("Embedding width changed while creating the matrix.")
        matrix[start : start + len(batch)] = encoded
        matrix.flush()
        progress.write_text(json.dumps({"n_done": start + len(batch), "n_total": len(documents)}), encoding="utf-8")
        print("encoded", start + len(batch), "/", len(documents), flush=True)
    progress.write_text(json.dumps({"n_done": len(documents), "n_total": len(documents)}), encoding="utf-8")
    return np.asarray(matrix), time.perf_counter() - started


def encode_corpus(built: dict, cache: Path, model_id: str, revision: str, device: str) -> tuple[np.ndarray, float, str]:
    from sentence_transformers import SentenceTransformer

    corpus_id = built["corpus_id"]
    matrix_path = cache / f"phase3_{corpus_id}.npy"
    progress = matrix_path.with_suffix(".progress.json")
    if matrix_path.exists() and progress.exists():
        state = json.loads(progress.read_text(encoding="utf-8"))
        matrix = np.load(matrix_path, mmap_mode="r")
        if matrix.shape[0] == len(built["documents"]) and state.get("n_done") == len(built["documents"]):
            print("loaded frozen embeddings", matrix.shape, flush=True)
            return np.asarray(matrix), 0.0, str(matrix_path)
    existing = None
    start_row = 0
    old = cache / f"phase2d_{PHASE2D_CORPUS_ID}.npy"
    if built["prefix_matches_phase2d"] and old.exists():
        loaded = np.load(old, mmap_mode="r")
        if loaded.shape[0] == built["prefix_n"]:
            existing = np.asarray(loaded)
            start_row = built["prefix_n"]
            print("reusing phase2d embeddings", existing.shape, flush=True)
    model = SentenceTransformer(model_id, revision=revision, device=device)
    matrix, seconds = _encode_rows(model, built["documents"], matrix_path, start_row, existing)
    del model
    return matrix, seconds, str(matrix_path)


def _support_row(example, hop: int, by_hash: dict[str, int]) -> int:
    step = next(item for item in example.decomposition if item.position == hop)
    paragraph = next(item for item in example.paragraphs if item.idx == step.paragraph_support_idx)
    return by_hash[passage_hash(paragraph.title, paragraph.text)]


def verify_index(built: dict, matrix: np.ndarray, question_ids: list[str], examples: dict, device: str, model_id: str, revision: str) -> dict:
    from sentence_transformers import SentenceTransformer

    documents = built["documents"]
    queries = []
    jobs = []
    for question_id in question_ids:
        example = examples[question_id]
        for hop, query, _gold in gold_bridge_queries(example):
            jobs.append((question_id, hop, query, _support_row(example, hop, built["by_hash"])))
            queries.append(query)
    model = SentenceTransformer(model_id, revision=revision, device=device)
    vectors = np.asarray(
        model.encode([BGE_QUERY_PREFIX + query for query in queries], batch_size=64, normalize_embeddings=True, convert_to_numpy=True),
        dtype=np.float32,
    )
    del model
    hits = []
    matrix_device = None
    torch = None
    if device == "cuda":
        import torch as torch_module

        torch = torch_module
        matrix_device = torch.from_numpy(matrix).to(device)
    for vector, (_question_id, hop, _query, support_row) in zip(vectors, jobs):
        if matrix_device is not None:
            scores = (matrix_device @ torch.from_numpy(vector).to(device)).detach().float().cpu().numpy()
        else:
            scores = matrix @ vector
        order = np.lexsort((np.arange(len(scores)), -scores))
        rank = int(np.where(order == support_row)[0][0]) + 1
        hits.append({"hop": hop, "recall_at_3": int(rank <= 3), "rank": rank})
    def mean(hop: int | None) -> float:
        chosen = hits if hop is None else [row for row in hits if row["hop"] == hop]
        return float(sum(row["recall_at_3"] for row in chosen) / len(chosen))

    return {
        "n_questions": len(question_ids),
        "n_hops": len(hits),
        "recall_at_3": mean(None),
        "recall_at_3_hop1": mean(1),
        "recall_at_3_hop2": mean(2),
        "held_out_questions_used": False,
        "query_type": "gold_bridge",
    }


def _chat(reader: Reader, messages: list[dict]) -> str:
    try:
        return reader.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return reader.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _continuation_logprob(reader: Reader, prompt_text: str, continuation: str) -> dict:
    import torch

    prompt_ids = reader.tokenizer(prompt_text, return_tensors="pt")["input_ids"][0]
    piece = reader.tokenizer(continuation, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    token_ids = [int(token) for token in piece.tolist()]
    if not token_ids:
        return {"logprob": None, "token_ids": []}
    full = torch.cat([prompt_ids, piece]).unsqueeze(0).to(reader.model.device)
    with torch.inference_mode():
        logits = reader.model(input_ids=full, attention_mask=torch.ones_like(full)).logits[0]
    start = int(prompt_ids.shape[0]) - 1
    total = 0.0
    for offset, token_id in enumerate(token_ids):
        total += float(torch.nn.functional.log_softmax(logits[start + offset].float(), dim=-1)[token_id].item())
    return {"logprob": total, "token_ids": token_ids}


def _sufficiency(reader: Reader, question: str, passages: list[dict]) -> dict:
    prompt = _chat(reader, sufficiency_messages(question, passages))
    yes = _continuation_logprob(reader, prompt, "Yes")
    no = _continuation_logprob(reader, prompt, "No")
    score = None
    if yes["logprob"] is not None and no["logprob"] is not None:
        score = yes_no_score(yes["logprob"], no["logprob"])
    return {"prompt_version": "sufficiency_v1", "yes_logprob": yes["logprob"], "no_logprob": no["logprob"], "score": score}


def _hop_from_search(query: str, found: dict, generation: dict) -> dict:
    return {
        "question": query,
        "retrieved": found["dense"],
        "dense_ids": found["dense_ids"],
        "bm25_ids": found["bm25_ids"],
        "dense_scores_top2": [float(score) for score in found["dense_scores_top2"]],
        "generation": generation,
    }


def _attach_eval(example, hops: list[dict], by_hash: dict[str, int], documents: list[dict], terminated: bool, final_prediction: str) -> dict:
    scored = []
    for hop in hops:
        step = next(item for item in example.decomposition if item.position == hop["hop"])
        paragraph = next(item for item in example.paragraphs if item.idx == step.paragraph_support_idx)
        gold_id = documents[by_hash[passage_hash(paragraph.title, paragraph.text)]]["global_id"]
        prediction = (hop.get("generation") or {}).get("parsed_answer") or ""
        shown = support_counts([item.get("global_id") for item in hop["retrieved"]], [gold_id])
        initial = support_counts(list(hop.get("dense_ids") or [])[:3], [gold_id])
        scored.append(
            {
                "hop": hop["hop"],
                "prediction": prediction,
                "gold": step.answer,
                "exact_match": exact_match(prediction, [step.answer]),
                "token_f1": token_f1(prediction, [step.answer]),
                "abstained": is_abstention(prediction),
                "malformed": usable_answer(hop["generation"]) == "malformed",
                "support_recall_at_3": initial["recall"],
                "gold_span_in_retrieved": gold_span_present(step.answer, hop["retrieved"]),
                "support_global_id": gold_id,
                "attached_after_inference": True,
            }
        )
    hop1 = scored[0]
    hop2 = scored[1] if len(scored) > 1 else None
    references = [example.answer, *example.answer_aliases]
    return {
        "attached_after_inference": True,
        "hop1_exact_match": hop1["exact_match"],
        "hop1_token_f1": hop1["token_f1"],
        "hop1_abstained": hop1["abstained"],
        "hop1_support_recall_at_3": hop1["support_recall_at_3"],
        "hop2_attempted": hop2 is not None,
        "hop2_exact_match": None if hop2 is None else hop2["exact_match"],
        "hop2_token_f1": None if hop2 is None else hop2["token_f1"],
        "hop2_support_recall_at_3": None if hop2 is None else hop2["support_recall_at_3"],
        "final_exact_match": exact_match(final_prediction, references),
        "final_token_f1": token_f1(final_prediction, references),
        "final_given_hop1_exact": hop1["exact_match"] == 1,
        "terminated": terminated,
        "hops": scored,
    }


def _done_keys(path: Path) -> set[tuple]:
    found = set()
    if not path.exists():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        found.add((row.get("stage"), row.get("prompt_version"), row.get("question_id")))
    return found


def run_reader_split(stage: str, question_ids: list[str], prompts: list[str], examples: dict, index, encoder, reader: Reader, built: dict, banned: set[str]) -> dict:
    if banned & set(question_ids):
        raise SystemExit("Refusing to generate held-out evaluation questions.")
    path = OUT / "phase3_predictions.jsonl"
    done = _done_keys(path)
    calls = {"reader": 0, "retrieval": 0, "sufficiency": 0}
    reader_seconds = []
    started = time.perf_counter()
    for question_id in question_ids:
        example = examples[question_id]
        view = example.inference_view()
        first_question = resolve_subquestion(view["subquestions"][0], {})
        missing_prompts = [prompt for prompt in prompts if (stage, prompt, question_id) not in done]
        if not missing_prompts:
            continue
        first_found = index.search(first_question, depth=3, query_vector=encoder.encode([first_question], is_query=True)[0])
        calls["retrieval"] += 1
        sufficiency = _sufficiency(reader, first_question, first_found["dense"])
        calls["sufficiency"] += 1
        for prompt in missing_prompts:
            reader.prompt_version = prompt
            started_q = time.perf_counter()
            generation = reader.answer(first_question, [{"title": item["title"], "text": item["text"]} for item in first_found["dense"]])
            calls["reader"] += 1
            reader_seconds.append(generation.seconds)
            hop1 = _hop_from_search(first_question, first_found, generation.as_dict())
            hop1["hop"] = 1
            hop1["evidence_sufficiency"] = sufficiency
            hop1["features_preview"] = extract_features(hop1)
            state = usable_answer(generation)
            hops = [hop1]
            terminated = state != "valid"
            reason = None if not terminated else f"hop1_{state}"
            final = generation.parsed_answer if not terminated else "insufficient evidence"
            if not terminated:
                second_question = resolve_subquestion(view["subquestions"][1], {1: generation.parsed_answer})
                second_found = index.search(second_question, depth=3, query_vector=encoder.encode([second_question], is_query=True)[0])
                calls["retrieval"] += 1
                generation2 = reader.answer(second_question, [{"title": item["title"], "text": item["text"]} for item in second_found["dense"]])
                calls["reader"] += 1
                reader_seconds.append(generation2.seconds)
                hop2 = _hop_from_search(second_question, second_found, generation2.as_dict())
                hop2["hop"] = 2
                hops.append(hop2)
                final = generation2.parsed_answer
            for hop in hops:
                hop["prompt_text"] = (hop.get("generation") or {}).get("prompt_text") or ""
            record = {
                "phase3_schema": 1,
                "stage": stage,
                "question_id": question_id,
                "prompt_version": prompt,
                "corpus_id": built["corpus_id"],
                "model_revision": reader.model_revision,
                "retrieval_method": "dense",
                "depth": 3,
                "evidence_policy": "hop_local",
                "terminated": terminated,
                "termination_reason": reason,
                "final_prediction": final,
                "hops": hops,
                "seconds": time.perf_counter() - started_q,
                "gold_leak_flags": gold_leak_flags(example, {"uses_gold": False, "hops": hops, "system": "sequential"}),
            }
            record["evaluation"] = _attach_eval(example, hops, built["by_hash"], built["documents"], terminated, final)
            append_jsonl(path, record)
            print(stage, prompt, question_id, record["evaluation"]["hop1_exact_match"], record["evaluation"]["final_exact_match"], flush=True)
    return {
        "calls": calls,
        "seconds": time.perf_counter() - started,
        "mean_reader_seconds": float(sum(reader_seconds) / len(reader_seconds)) if reader_seconds else None,
        "n_reader_calls_timed": len(reader_seconds),
    }


def _load_reader(config) -> Reader:
    reader = Reader(
        model_id=config["reader"]["model_id"],
        revision=config["reader"]["revision"],
        quantization=config["reader"]["quantization"],
        max_new_tokens=int(config["reader"]["max_new_tokens"]),
        max_context_tokens=int(config["reader"]["max_context_tokens"]),
        prompt_version="reader_v2",
    )
    reader.load()
    if reader.model_revision != PINNED_READER:
        raise SystemExit(f"Reader revision {reader.model_revision} does not match the pin.")
    return reader


def _index(built: dict, matrix: np.ndarray):
    from src.phase2c import SharedIndex

    documents = [
        CorpusDocument(
            global_id=document["global_id"],
            title=document["title"],
            text=document["text"],
            content_hash=document["content_hash"],
        )
        for document in built["documents"]
    ]
    index = SharedIndex(documents)
    index.set_embeddings(matrix)
    return index


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", nargs="+", choices=["corpus", "verify", "prompts", "generate"], required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    cache = configure_cache_env()
    config = load_config(REPO_ROOT / "configs" / "base.yaml")
    set_seeds(int(config["seed"]))
    if config["retrieval"]["dense_revision"] != PINNED_DENSE:
        raise SystemExit("Dense revision is not the pinned BGE snapshot.")
    manifest = json.loads((REPO_ROOT / "artifacts" / "manifests" / "splits_v1.json").read_text(encoding="utf-8"))
    banned = set(manifest["splits"]["evaluation"]["ids"])
    data_dir = resolve_data_dir()
    train = data_dir / config["dataset"]["train_file"]
    validation = data_dir / config["dataset"]["validation_file"]
    if not train.exists() or not validation.exists():
        from huggingface_hub import hf_hub_download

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
    OUT.mkdir(parents=True, exist_ok=True)
    dump_json(OUT / "prompt_selection_rule.json", SELECTION_RULE)
    built = build_frozen_corpus(train, validation)
    print(
        "corpus",
        built["n_train_raw"],
        "+",
        built["n_validation_raw"],
        "unique",
        len(built["documents"]),
        built["corpus_id"],
        "prefix",
        built["prefix_id"],
        built["prefix_matches_phase2d"],
        flush=True,
    )
    diagnostic = json.loads((REPO_ROOT / "artifacts" / "phase2d" / "diagnostic_sample.json").read_text(encoding="utf-8"))
    sample_path = OUT / "prompt_comparison_sample.json"
    if sample_path.exists():
        prompt_ids = json.loads(sample_path.read_text(encoding="utf-8"))["ids"]
    else:
        prompt_ids = prompt_comparison_ids(diagnostic["questions"])
        dump_json(sample_path, {"seed": 20261217, "size": len(prompt_ids), "ids": prompt_ids, "source": "phase2d diagnostic sample"})
    if set(prompt_ids) & banned or set(manifest["splits"]["calibration"]["ids"]) & banned:
        raise SystemExit("A requested split intersects the held-out evaluation ids.")
    manifest_out = {
        "corpus_id": built["corpus_id"],
        "prefix_matches_phase2d": built["prefix_matches_phase2d"],
        "prefix_id": built["prefix_id"],
        "n_unique": len(built["documents"]),
        "n_train_paragraphs_raw": built["n_train_raw"],
        "n_validation_paragraphs_raw": built["n_validation_raw"],
        "n_added_beyond_phase2d": len(built["documents"]) - built["prefix_n"],
        "validation_fields_retained": ["title", "text"],
        "held_out_question_text_loaded": False,
        "held_out_answers_loaded": False,
        "held_out_support_flags_loaded": False,
        "dataset_revision": config["dataset"]["revision"],
        "dense_revision": config["retrieval"]["dense_revision"],
        "reader_revision": config["reader"]["revision"],
        "build_seconds": built["build_seconds"],
    }
    if args.prepare_only or args.stage == ["corpus"] and args.prepare_only:
        dump_json(OUT / "phase3_corpus_prepare.json", manifest_out)
        return
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if "corpus" in args.stage or "verify" in args.stage or "prompts" in args.stage or "generate" in args.stage:
        matrix, embed_seconds, matrix_path = encode_corpus(
            built, cache, config["retrieval"]["dense_model"], config["retrieval"]["dense_revision"], device
        )
        manifest_out["embedding_seconds"] = embed_seconds
        manifest_out["embedding_shape"] = list(matrix.shape)
        manifest_out["embedding_bytes"] = int(matrix.nbytes)
        manifest_out["embedding_cache"] = matrix_path
    if args.prepare_only:
        dump_json(OUT / "phase3_corpus_prepare.json", manifest_out)
        return
    if "verify" in args.stage:
        examples = load_examples_by_ids(train, set(diagnostic["ids"]))
        verification = verify_index(
            built, matrix, diagnostic["ids"], examples, device, config["retrieval"]["dense_model"], config["retrieval"]["dense_revision"]
        )
        dump_json(OUT / "phase3_index_verification.json", verification)
        print("verify", verification, flush=True)
    if "prompts" in args.stage or "generate" in args.stage:
        index_started = time.perf_counter()
        index = _index(built, matrix)
        manifest_out["bm25_index_seconds"] = time.perf_counter() - index_started
        encoder = DenseEncoder(
            config["retrieval"]["dense_model"],
            config["retrieval"]["dense_revision"],
            device=device,
            cache_path=cache / f"phase3_query_{built['corpus_id']}.npz",
        )
        reader = _load_reader(config)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        if "prompts" in args.stage:
            examples = load_examples_by_ids(train, set(prompt_ids))
            prompt_runtime = run_reader_split(
                "prompt_comparison",
                prompt_ids,
                ["reader_v2", "reader_v2_best_effort"],
                examples,
                index,
                encoder,
                reader,
                built,
                banned,
            )
            manifest_out["prompt_comparison_runtime"] = prompt_runtime
        if "generate" in args.stage:
            selected_path = OUT / "selected_prompt.json"
            if not selected_path.exists():
                raise SystemExit("selected_prompt.json is missing. Apply the frozen rule before calibration generation.")
            selected = json.loads(selected_path.read_text(encoding="utf-8"))
            if selected.get("decision") != "select" or not selected.get("selected_prompt"):
                raise SystemExit("The frozen rule did not select a prompt. Calibration generation stays paused.")
            wanted = {}
            for split in ("calibration", "development"):
                ids = manifest["splits"][split]["ids"]
                if set(ids) & banned:
                    raise SystemExit(f"{split} intersects the held-out ids.")
                wanted[split] = ids
            examples = load_examples_by_ids(train, set(wanted["calibration"]) | set(wanted["development"]))
            generate_runtime = {}
            for split, ids in wanted.items():
                generate_runtime[split] = run_reader_split(
                    split, ids, [selected["selected_prompt"]], examples, index, encoder, reader, built, banned
                )
            manifest_out["generate_runtime"] = generate_runtime
        if torch.cuda.is_available():
            manifest_out["peak_gpu_bytes"] = int(torch.cuda.max_memory_allocated())
            manifest_out["gpu_name"] = torch.cuda.get_device_name(0)
    dump_json(OUT / "phase3_run_manifest.json", manifest_out)
    print("PHASE3_STAGE_DONE", args.stage, flush=True)


if __name__ == "__main__":
    main()
