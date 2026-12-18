"""Phase 2c GPU runner.

Writes only under artifacts/phase2c and the cache directory. Phase 2b files
and the held-out evaluation split are not modified.

Condition A reuses the Phase 2b reader_v2 generations when their provenance
matches. Conditions B and C retrieve from the shared corpus. Evidence
sufficiency and query reformulation are new reader calls.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import append_jsonl, configure_cache_env, dump_json, load_config, resolve_data_dir, set_seeds
from src.corpus import build_shared_corpus, question_global_ids, support_global_ids, write_provenance
from src.data import load_examples_by_ids
from src.evaluation import exact_match, is_abstention, support_counts, token_f1
from src.generation import Reader
from src.phase2c import (
    PRIMARY_FEATURES,
    SharedIndex,
    extract_features,
    gold_span_present,
    pack_passages,
    parse_reformulation,
    prompt_identity,
    reformulation_messages,
    sufficiency_messages,
    yes_no_score,
)
from src.pipeline import oracle_bridge_queries, usable_answer
from src.prompts import resolve_subquestion
from src.retrieval import DenseEncoder

SCHEMA = 1
PINNED_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
OUT = REPO_ROOT / "artifacts" / "phase2c"


def _chat(reader: Reader, messages: list[dict[str, str]]) -> str:
    try:
        return reader.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return reader.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _generate(reader: Reader, messages: list[dict[str, str]], max_new_tokens: int) -> dict:
    import torch

    prompt = _chat(reader, messages)
    inputs = reader.tokenizer(prompt, return_tensors="pt")
    inputs = {key: value.to(reader.model.device) for key, value in inputs.items()}
    prompt_tokens = int(inputs["input_ids"].shape[1])
    started = time.perf_counter()
    with torch.inference_mode():
        outputs = reader.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            pad_token_id=reader.tokenizer.pad_token_id,
            use_cache=True,
        )
    seconds = time.perf_counter() - started
    generated = outputs[0, prompt_tokens:]
    raw = reader.tokenizer.decode(generated, skip_special_tokens=True).strip()
    return {"raw_output": raw, "seconds": seconds, "prompt_tokens": prompt_tokens, "prompt_text": prompt}


def _continuation_logprob(reader: Reader, prompt_text: str, continuation: str) -> dict:
    import torch
    import torch.nn.functional as F

    prompt_ids = reader.tokenizer(prompt_text, return_tensors="pt")["input_ids"][0]
    piece = reader.tokenizer(continuation, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    token_ids = [int(token) for token in piece.tolist()]
    if not token_ids:
        return {"logprob": None, "token_ids": [], "n_tokens": 0}
    full = torch.cat([prompt_ids, piece]).unsqueeze(0).to(reader.model.device)
    attention = torch.ones_like(full)
    with torch.inference_mode():
        logits = reader.model(input_ids=full, attention_mask=attention).logits[0]
    start = int(prompt_ids.shape[0]) - 1
    total = 0.0
    for offset, token_id in enumerate(token_ids):
        log_probabilities = F.log_softmax(logits[start + offset].float(), dim=-1)
        total += float(log_probabilities[token_id].item())
    return {"logprob": total, "token_ids": token_ids, "n_tokens": len(token_ids)}


def _score_lookup(scores: dict, idx: int) -> float:
    if idx in scores:
        return float(scores[idx])
    return float(scores[str(idx)])


def _reader_messages(question: str, passages) -> list[dict[str, str]]:
    from src.prompts import build_messages

    return build_messages(question, passages, "reader_v2")


def _fits_factory_clean(reader: Reader, question: str):
    limit = reader.max_context_tokens - reader.max_new_tokens

    def fits(passages) -> bool:
        prompt = _chat(reader, _reader_messages(question, passages))
        length = len(reader.tokenizer(prompt, add_special_tokens=False)["input_ids"])
        return length <= limit

    return fits


def verify_condition_a(path: Path, pilot_ids: list[str]) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id = {row["question_id"]: row for row in rows}
    missing = [question_id for question_id in pilot_ids if question_id not in by_id]
    if missing or len(rows) != len(pilot_ids):
        raise SystemExit(f"reader_v2 file does not cover the pilot: missing={missing[:3]} n={len(rows)}")
    marker = "Extract the shortest entity name"
    for question_id in pilot_ids:
        row = by_id[question_id]
        trajectory = row["trajectory"]
        hop = trajectory["hops"][0]
        generation = hop["generation"]
        if row.get("prompt_version") != "reader_v2":
            raise SystemExit(f"{question_id} is not reader_v2")
        if generation.get("model_revision") != PINNED_REVISION:
            raise SystemExit(f"{question_id} revision {generation.get('model_revision')}")
        if trajectory.get("retrieval_method") != "dense" or trajectory.get("evidence_policy") != "hop_local":
            raise SystemExit(f"{question_id} retrieval configuration does not match condition A")
        if marker not in (hop.get("prompt_text") or ""):
            raise SystemExit(f"{question_id} prompt text is not reader_v2")
        extra = generation.get("extra") or {}
        if extra.get("quantization") != "4bit":
            raise SystemExit(f"{question_id} was not 4-bit")
    return [by_id[question_id] for question_id in pilot_ids]


def _hop_shell(question: str, retrieved: list[dict], dense_ids, bm25_ids, dense_top2, generation: dict) -> dict:
    return {
        "question": question,
        "retrieved": retrieved,
        "dense_ids": list(dense_ids),
        "bm25_ids": list(bm25_ids),
        "dense_scores_top2": [float(score) for score in dense_top2],
        "generation": generation,
    }


def _from_stored_hop(hop: dict) -> dict:
    scores = hop["retrieval_scores"]
    dense_order = [int(idx) for idx in scores["dense_order"]]
    bm25_order = [int(idx) for idx in scores["bm25_order"]]
    retrieved = []
    for item in hop["retrieved"]:
        retrieved.append(
            {
                "idx": int(item["idx"]),
                "global_id": None,
                "title": item.get("title") or "",
                "text": item.get("text") or "",
                "score": float(item.get("score") or 0.0),
                "rank": int(item.get("rank") or 0),
                "method": item.get("method") or "dense",
            }
        )
    return _hop_shell(
        hop["question"],
        retrieved,
        dense_order[:3],
        bm25_order[:3],
        [_score_lookup(scores["dense_scores"], idx) for idx in dense_order[:2]],
        hop["generation"],
    )


def _from_search(query: str, found: dict, generation: dict | None) -> dict:
    return _hop_shell(query, found["dense"], found["dense_ids"], found["bm25_ids"], found["dense_scores_top2"], generation or {})


def _query_vector(encoder: DenseEncoder, text: str):
    return encoder.encode([text], is_query=True)[0]


def _sufficiency(reader: Reader, question: str, passages: list[dict], checks: list[dict]) -> dict:
    messages = sufficiency_messages(question, passages)
    prompt = _chat(reader, messages)
    yes = _continuation_logprob(reader, prompt, "Yes")
    no = _continuation_logprob(reader, prompt, "No")
    if len(checks) < 3:
        checks.append({"question": question[:180], "yes": yes, "no": no})
    score = None
    if yes["logprob"] is not None and no["logprob"] is not None:
        score = yes_no_score(yes["logprob"], no["logprob"])
    return {
        "prompt_version": "sufficiency_v1",
        "yes_logprob": yes["logprob"],
        "no_logprob": no["logprob"],
        "yes_token_ids": yes["token_ids"],
        "no_token_ids": no["token_ids"],
        "score": score,
        "raw_prompt_preview": prompt[:400],
    }


def _attach_eval(example, hop_records: list[dict], id_map: dict[int, str], id_space: str, terminated: bool, final_prediction: str) -> dict:
    hops = []
    for position, hop in enumerate(hop_records, start=1):
        step = example.decomposition[position - 1]
        prediction = (hop.get("generation") or {}).get("parsed_answer") or ""
        if id_space == "local":
            shown_ids = [item.get("idx") for item in hop["retrieved"]]
            initial_ids = list(hop.get("dense_ids") or shown_ids)[:3]
            gold_ids = [step.paragraph_support_idx]
        else:
            shown_ids = [item.get("global_id") for item in hop["retrieved"]]
            initial_ids = list(hop.get("dense_ids") or shown_ids)[:3]
            gold_ids = [id_map[step.paragraph_support_idx]]
        shown = support_counts(shown_ids, gold_ids)
        initial = support_counts(initial_ids, gold_ids)
        hops.append(
            {
                "hop": position,
                "prediction": prediction,
                "gold": step.answer,
                "exact_match": exact_match(prediction, [step.answer]),
                "token_f1": token_f1(prediction, [step.answer]),
                "abstained": is_abstention(prediction),
                "support_recall_at_3": initial["recall"],
                "support_recall_shown": shown["recall"],
                "support_hit": initial["hit_all"],
                "gold_span_in_retrieved": gold_span_present(step.answer, hop["retrieved"]),
                "n_passages_shown": len(hop["retrieved"]),
                "attached_after_inference": True,
            }
        )
    references = [example.answer, *example.answer_aliases]
    hop1 = hops[0]
    hop2 = hops[1] if len(hops) > 1 else None
    return {
        "attached_after_inference": True,
        "id_space": id_space,
        "hop1_exact_match": hop1["exact_match"],
        "hop1_token_f1": hop1["token_f1"],
        "hop1_abstained": hop1["abstained"],
        "hop1_support_recall_at_3": hop1["support_recall_at_3"],
        "hop1_gold_span_in_retrieved": hop1["gold_span_in_retrieved"],
        "hop2_exact_match": None if hop2 is None else hop2["exact_match"],
        "hop2_token_f1": None if hop2 is None else hop2["token_f1"],
        "hop2_support_recall_at_3": None if hop2 is None else hop2["support_recall_at_3"],
        "hop2_attempted": hop2 is not None,
        "final_exact_match": exact_match(final_prediction, references),
        "final_token_f1": token_f1(final_prediction, references),
        "final_prediction": final_prediction,
        "terminated": terminated,
        "hops": hops,
        "final_given_hop1_exact": hop1["exact_match"] == 1,
    }


def _gold_bridge(example, index: SharedIndex, encoder: DenseEncoder, id_map: dict[int, str], restrict: list[str] | None) -> dict:
    diagnostic = {"uses_gold_query": True, "affects_generation": False, "hops": []}
    for hop, question, gold_local in oracle_bridge_queries(example):
        found = index.search(question, depth=3, restrict_to=restrict, query_vector=_query_vector(encoder, question))
        gold_ids = [id_map[idx] for idx in gold_local]
        recall = support_counts(found["dense_ids"], gold_ids)["recall"]
        diagnostic["hops"].append(
            {
                "hop": hop,
                "query": question,
                "dense_ids": found["dense_ids"],
                "support_recall_at_3": recall,
            }
        )
    return diagnostic


def _read(reader: Reader, question: str, passages: list[dict]):
    return reader.answer(question, [{"title": item["title"], "text": item["text"]} for item in passages])


def _run_shared(example, reader: Reader, index: SharedIndex, encoder: DenseEncoder, corpus_id: str) -> dict:
    started = time.perf_counter()
    view = example.inference_view()
    first = resolve_subquestion(view["subquestions"][0], {})
    found = index.search(first, depth=3, query_vector=_query_vector(encoder, first))
    generation = _read(reader, first, found["dense"])
    hop1 = _from_search(first, found, generation.as_dict())
    state = usable_answer(generation)
    calls = {"reader": 1, "retrieval": 1}
    if state != "valid":
        return {
            "hops": [hop1],
            "terminated": True,
            "termination_reason": f"hop1_{state}",
            "final_prediction": "insufficient evidence",
            "seconds": time.perf_counter() - started,
            "calls": calls,
            "corpus_id": corpus_id,
        }
    second = resolve_subquestion(view["subquestions"][1], {1: generation.parsed_answer})
    found2 = index.search(second, depth=3, query_vector=_query_vector(encoder, second))
    generation2 = _read(reader, second, found2["dense"])
    calls["reader"] += 1
    calls["retrieval"] += 1
    return {
        "hops": [hop1, _from_search(second, found2, generation2.as_dict())],
        "terminated": False,
        "termination_reason": None,
        "final_prediction": generation2.parsed_answer,
        "seconds": time.perf_counter() - started,
        "calls": calls,
        "corpus_id": corpus_id,
    }


def _recover(example, reader: Reader, index: SharedIndex, encoder: DenseEncoder, baseline: dict) -> dict:
    started = time.perf_counter()
    hop1 = json.loads(json.dumps(baseline["hops"][0]))
    question = hop1["question"]
    original = hop1["retrieved"]
    reform = _generate(reader, reformulation_messages(question), max_new_tokens=48)
    parsed = parse_reformulation(reform["raw_output"])
    extra = {"dense": [], "dense_ids": [], "bm25_ids": [], "dense_scores_top2": []}
    if parsed:
        extra = index.search(parsed, depth=3, query_vector=_query_vector(encoder, parsed))
    seen = {item["global_id"] for item in original}
    novel = [item for item in extra["dense"] if item["global_id"] not in seen]
    packed = pack_passages(original, novel, _fits_factory_clean(reader, question))
    recovery = {
        "original_question": question,
        "raw_reformulation": reform["raw_output"],
        "parsed_query": parsed,
        "reformulation_seconds": reform["seconds"],
        "n_additional_retrieved": len(extra["dense"]),
        "n_novel": len(novel),
        "n_original_included": packed["n_original"],
        "n_additional_included": packed["n_additional_included"],
        "n_excluded": packed["n_excluded"],
        "n_truncated_events": packed["n_truncated_events"],
        "excluded": packed["excluded"],
        "new_evidence": packed["new_evidence"],
        "noop": not packed["new_evidence"],
        "supplementary_included": [item for item in packed["passages"] if item.get("global_id") not in seen],
    }
    calls = {"reader": 0, "retrieval": 1 if parsed else 0, "reformulation": 1}
    if recovery["noop"]:
        hops = list(baseline["hops"])
        final = baseline["final_prediction"]
        terminated = baseline["terminated"]
        reason = baseline["termination_reason"]
    else:
        generation = _read(reader, question, packed["passages"])
        calls["reader"] += 1
        revised = _hop_shell(
            question,
            packed["passages"],
            hop1["dense_ids"],
            hop1["bm25_ids"],
            hop1["dense_scores_top2"],
            generation.as_dict(),
        )
        revised["initial_generation"] = hop1["generation"]
        revised["reformulated_query"] = parsed
        state = usable_answer(generation)
        if state != "valid":
            hops = [revised]
            final = "insufficient evidence"
            terminated = True
            reason = f"hop1_{state}"
        else:
            second = resolve_subquestion(example.inference_view()["subquestions"][1], {1: generation.parsed_answer})
            found2 = index.search(second, depth=3, query_vector=_query_vector(encoder, second))
            generation2 = _read(reader, second, found2["dense"])
            calls["reader"] += 1
            calls["retrieval"] += 1
            hops = [revised, _from_search(second, found2, generation2.as_dict())]
            final = generation2.parsed_answer
            terminated = False
            reason = None
    return {
        "hops": hops,
        "terminated": terminated,
        "termination_reason": reason,
        "final_prediction": final,
        "seconds": time.perf_counter() - started,
        "calls": calls,
        "recovery": recovery,
        "corpus_id": baseline["corpus_id"],
    }


def _load_done(path: Path) -> dict[tuple[str, str], dict]:
    done = {}
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("phase2c_schema") != SCHEMA:
            raise SystemExit(f"Existing predictions use schema {row.get('phase2c_schema')}, expected {SCHEMA}")
        done[(row["condition"], row["question_id"])] = row
    return done


def _write_features(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "condition",
        "question_id",
        *PRIMARY_FEATURES,
        "answer_occurrence_status",
        "answer_characters",
        "generated_tokens",
        "hop1_exact_match",
        "hop1_abstained",
        "semantic_correctness",
        "evidence_sufficiency_label",
        "failure_type",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            if row["condition"] not in {"A", "B"}:
                continue
            hop = row["hops"][0]
            features = extract_features(hop)
            payload = {
                "condition": row["condition"],
                "question_id": row["question_id"],
                "hop1_exact_match": row["evaluation"]["hop1_exact_match"],
                "hop1_abstained": int(row["evaluation"]["hop1_abstained"]),
                "semantic_correctness": "",
                "evidence_sufficiency_label": "",
                "failure_type": "",
            }
            payload.update(features)
            writer.writerow({key: payload.get(key, "") for key in fields})


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _aggregate(rows: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = {"A": [], "B": [], "C": []}
    for row in rows:
        grouped[row["condition"]].append(row)
    summary = {}
    for condition, items in grouped.items():
        hop2 = [row["evaluation"]["hop2_support_recall_at_3"] for row in items if row["evaluation"]["hop2_attempted"]]
        given = [row for row in items if row["evaluation"]["hop1_exact_match"] == 1]
        gold = [row.get("gold_bridge") or {} for row in items]
        gold_h2 = []
        for item in gold:
            hops = {hop["hop"]: hop for hop in item.get("hops") or []}
            if 2 in hops:
                gold_h2.append(hops[2]["support_recall_at_3"])
        summary[condition] = {
            "n": len(items),
            "hop1_support_recall_at_3": _mean([row["evaluation"]["hop1_support_recall_at_3"] for row in items]),
            "hop2_support_recall_at_3_if_attempted": _mean(hop2),
            "hop2_attempted": sum(row["evaluation"]["hop2_attempted"] for row in items),
            "hop1_exact_match": _mean([row["evaluation"]["hop1_exact_match"] for row in items]),
            "hop1_token_f1": _mean([row["evaluation"]["hop1_token_f1"] for row in items]),
            "hop1_abstention_rate": _mean([float(row["evaluation"]["hop1_abstained"]) for row in items]),
            "final_exact_match": _mean([row["evaluation"]["final_exact_match"] for row in items]),
            "final_token_f1": _mean([row["evaluation"]["final_token_f1"] for row in items]),
            "final_exact_match_given_hop1_exact": _mean([row["evaluation"]["final_exact_match"] for row in given]),
            "n_hop1_exact": len(given),
            "n_terminated": sum(row["terminated"] for row in items),
            "gold_bridge_hop2_recall_at_3": _mean(gold_h2),
            "reader_seconds": _mean([row.get("seconds") or 0 for row in items]),
        }
    return summary


def main() -> None:
    started = time.perf_counter()
    cache = configure_cache_env()
    config = load_config("configs/base.yaml")
    set_seeds(int(config["seed"]))
    if config["reader"]["revision"] != PINNED_REVISION:
        raise SystemExit("base.yaml reader revision is not the pinned Phase 2b snapshot.")
    manifest = json.loads((REPO_ROOT / "artifacts" / "manifests" / "splits_v1.json").read_text(encoding="utf-8"))
    data_dir = resolve_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    train = data_dir / config["dataset"]["train_file"]
    if not train.exists():
        from huggingface_hub import hf_hub_download

        for name in (config["dataset"]["train_file"], config["dataset"]["validation_file"]):
            hf_hub_download(
                repo_id=config["dataset"]["repo"],
                filename=name,
                repo_type="dataset",
                revision=config["dataset"]["revision"],
                local_dir=str(data_dir),
            )
    if not train.exists():
        raise SystemExit(f"Dataset file is missing: {train}")
    OUT.mkdir(parents=True, exist_ok=True)
    corpus_started = time.perf_counter()
    corpus = build_shared_corpus(manifest, data_dir, config)
    if corpus.pilot_support_missing:
        raise SystemExit(f"Pilot supports missing from the shared corpus: {corpus.pilot_support_missing[:3]}")
    write_provenance(OUT / "corpus_provenance.jsonl", corpus)
    dump_json(OUT / "corpus_summary.json", corpus.as_summary())
    print("corpus", corpus.n_before, "->", corpus.n_after, corpus.corpus_id, "build", round(corpus.build_seconds, 2))

    pilot_ids = manifest["splits"]["pilot"]["ids"]
    examples = load_examples_by_ids(train, set(pilot_ids))
    stored = verify_condition_a(REPO_ROOT / "artifacts" / "predictions" / "phase2b_reader_v2.jsonl", pilot_ids)
    stored_by_id = {row["question_id"]: row for row in stored}

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = DenseEncoder(
        config["retrieval"]["dense_model"],
        config["retrieval"].get("dense_revision"),
        device=device,
        cache_path=cache / f"phase2c_bge_{corpus.corpus_id}.npz",
    )
    index = SharedIndex(corpus.documents)
    embed_path = cache / f"phase2c_matrix_{corpus.corpus_id}.npy"
    embed_started = time.perf_counter()
    if embed_path.exists():
        matrix = __import__("numpy").load(embed_path)
        index.set_embeddings(matrix)
        embed_seconds = 0.0
        print("loaded embeddings", matrix.shape)
    else:
        matrix = encoder.encode(index.formatted, is_query=False)
        index.set_embeddings(matrix)
        __import__("numpy").save(embed_path, matrix)
        encoder.flush()
        embed_seconds = time.perf_counter() - embed_started
        print("encoded", matrix.shape, "seconds", round(embed_seconds, 1))
    index_bytes = int(matrix.nbytes) + sum(len(doc.text) + len(doc.title) for doc in corpus.documents)

    reader = Reader(
        model_id=config["reader"]["model_id"],
        revision=config["reader"]["revision"],
        quantization=config["reader"]["quantization"],
        max_new_tokens=int(config["reader"]["max_new_tokens"]),
        max_context_tokens=int(config["reader"]["max_context_tokens"]),
        prompt_version="reader_v2",
    )
    reader.load()
    if reader.model_revision != PINNED_REVISION:
        raise SystemExit(f"Loaded revision {reader.model_revision} does not match the pin.")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print("reader", reader.model_revision, "device", device)

    pred_path = OUT / "phase2c_predictions.jsonl"
    done = _load_done(pred_path)
    checks: list[dict] = []
    totals = {"sufficiency": 0, "reformulation": 0, "reader": 0, "retrieval": 0}

    for question_id in pilot_ids:
        example = examples[question_id]
        id_map = support_global_ids(corpus, question_id)
        subset = question_global_ids(corpus, question_id)
        if ("A", question_id) not in done:
            source = stored_by_id[question_id]["trajectory"]
            hops = [_from_stored_hop(hop) for hop in source["hops"]]
            for hop in hops:
                for item in hop["retrieved"]:
                    item["global_id"] = id_map.get(item["idx"])
            sufficiency = _sufficiency(reader, hops[0]["question"], hops[0]["retrieved"], checks)
            hops[0]["evidence_sufficiency"] = sufficiency
            totals["sufficiency"] += 1
            final = source.get("final_prediction") or "insufficient evidence"
            record = {
                "phase2c_schema": SCHEMA,
                "condition": "A",
                "question_id": question_id,
                "corpus": "question_candidates",
                "corpus_id": corpus.corpus_id,
                "reused_reader_v2": True,
                "model_revision": reader.model_revision,
                "prompt_version": "reader_v2",
                "retrieval_method": "dense",
                "depth": 3,
                "recovery": None,
                "terminated": bool(source.get("terminated")),
                "termination_reason": source.get("termination_reason"),
                "final_prediction": final,
                "hops": hops,
                "seconds": 0.0,
                "calls": {"reader": 0, "retrieval": 0, "sufficiency": 1},
            }
            record["evaluation"] = _attach_eval(example, hops, id_map, "local", record["terminated"], final)
            record["gold_bridge"] = _gold_bridge(example, index, encoder, id_map, subset)
            append_jsonl(pred_path, record)
            done[("A", question_id)] = record
            print("A", question_id, record["evaluation"]["hop1_exact_match"], round(sufficiency["score"] or -1, 3))

        if ("B", question_id) not in done:
            run = _run_shared(example, reader, index, encoder, corpus.corpus_id)
            sufficiency = _sufficiency(reader, run["hops"][0]["question"], run["hops"][0]["retrieved"], checks)
            run["hops"][0]["evidence_sufficiency"] = sufficiency
            totals["sufficiency"] += 1
            totals["reader"] += run["calls"]["reader"]
            totals["retrieval"] += run["calls"]["retrieval"]
            record = {
                "phase2c_schema": SCHEMA,
                "condition": "B",
                "question_id": question_id,
                "corpus": "shared",
                "corpus_id": corpus.corpus_id,
                "reused_reader_v2": False,
                "model_revision": reader.model_revision,
                "prompt_version": "reader_v2",
                "retrieval_method": "dense",
                "depth": 3,
                "recovery": None,
                "terminated": run["terminated"],
                "termination_reason": run["termination_reason"],
                "final_prediction": run["final_prediction"],
                "hops": run["hops"],
                "seconds": run["seconds"],
                "calls": run["calls"],
            }
            record["evaluation"] = _attach_eval(example, run["hops"], id_map, "global", run["terminated"], run["final_prediction"])
            record["gold_bridge"] = _gold_bridge(example, index, encoder, id_map, None)
            append_jsonl(pred_path, record)
            done[("B", question_id)] = record
            print("B", question_id, record["evaluation"]["hop1_exact_match"], record["evaluation"]["final_exact_match"])

        if ("C", question_id) not in done:
            baseline = done[("B", question_id)]
            run = _recover(example, reader, index, encoder, baseline)
            totals["reformulation"] += 1
            totals["reader"] += run["calls"]["reader"]
            totals["retrieval"] += run["calls"]["retrieval"]
            record = {
                "phase2c_schema": SCHEMA,
                "condition": "C",
                "question_id": question_id,
                "corpus": "shared",
                "corpus_id": corpus.corpus_id,
                "reused_reader_v2": False,
                "model_revision": reader.model_revision,
                "prompt_version": "reader_v2",
                "retrieval_method": "dense",
                "depth": 3,
                "recovery": run["recovery"],
                "terminated": run["terminated"],
                "termination_reason": run["termination_reason"],
                "final_prediction": run["final_prediction"],
                "hops": run["hops"],
                "seconds": run["seconds"],
                "calls": run["calls"],
            }
            record["evaluation"] = _attach_eval(example, run["hops"], id_map, "global", run["terminated"], run["final_prediction"])
            record["gold_bridge"] = baseline.get("gold_bridge")
            append_jsonl(pred_path, record)
            done[("C", question_id)] = record
            print("C", question_id, "noop" if run["recovery"]["noop"] else "regen", record["evaluation"]["final_exact_match"])

    rows = [done[(condition, question_id)] for condition in ("A", "B", "C") for question_id in pilot_ids]
    _write_features(rows, OUT / "phase2c_features.csv")
    metrics = {
        "status": "gpu_complete_labels_pending",
        "conditions": _aggregate(rows),
        "calls": totals,
        "embed_seconds": embed_seconds,
        "corpus": corpus.as_summary(),
        "index_bytes": index_bytes,
        "sufficiency_token_checks": checks,
        "wall_seconds": time.perf_counter() - started,
        "peak_gpu_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None,
        "note": "Semantic labels, feature discrimination, and the paired bootstrap are filled by scripts/finalize_phase2c.py after provisional annotation.",
    }
    dump_json(OUT / "phase2c_metrics.json", metrics)
    dump_json(
        OUT / "phase2c_manifest.json",
        {
            "phase": "2c",
            "schema": SCHEMA,
            "status": "gpu_complete_annotation_pending",
            "seed": config["seed"],
            "model_id": reader.model_id,
            "model_revision": reader.model_revision,
            "tokenizer_revision": reader.tokenizer_revision,
            "dense_model": config["retrieval"]["dense_model"],
            "dense_revision": config["retrieval"].get("dense_revision"),
            "prompts": prompt_identity(),
            "corpus": corpus.as_summary(),
            "index_bytes": index_bytes,
            "embed_seconds": embed_seconds,
            "device": device,
            "peak_gpu_bytes": metrics["peak_gpu_bytes"],
            "held_out_evaluation_used": False,
            "phase2b_files_overwritten": False,
        },
    )
    print("done", round(time.perf_counter() - started, 1), "peak", metrics["peak_gpu_bytes"])


if __name__ == "__main__":
    main()
