"""Phase 2b GPU checks. Does not refit uncertainty models or touch the held-out split.

Writes new files only. The original pilot JSONL is read and not modified.
Run this on a Kaggle T4 after the repository has been extracted to
/kaggle/working/text_mining_project. Do not run scripts/run_pilot.py again.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import append_jsonl, configure_cache_env, dump_json, load_config, resolve_data_dir
from src.data import load_examples_by_ids
from src.evaluation import is_abstention
from src.passages import format_passage
from src.pipeline import run_sequential, score_trajectory, usable_answer
from src.prompts import resolve_subquestion
from src.retrieval import DenseEncoder, QuestionRetriever
from src.verification import load_nli, proposition_from_question_answer, score_entailment

VALIDATION_IDS = [
    "2hop__135584_34638",
    "2hop__437542_123897",
    "2hop__445223_89167",
    "2hop__791417_49333",
    "2hop__515667_13640",
    "2hop__15010_14937",
    "2hop__366769_65151",
    "2hop__357909_3983",
    "2hop__599994_62671",
    "2hop__167272_53519",
    "2hop__488256_83984",
    "2hop__543102_77478",
    "2hop__697916_378383",
]


def _ensure_dataset(config) -> Path:
    data_dir = resolve_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    train = data_dir / config["dataset"]["train_file"]
    if train.exists():
        return data_dir
    from huggingface_hub import hf_hub_download

    for name in (config["dataset"]["train_file"], config["dataset"]["validation_file"]):
        hf_hub_download(
            repo_id=config["dataset"]["repo"],
            filename=name,
            repo_type="dataset",
            revision=config["dataset"]["revision"],
            local_dir=str(data_dir),
        )
    return data_dir


def _teacher_force(reader, prompt_text: str, raw_output: str) -> dict:
    import torch
    import torch.nn.functional as F

    tokenizer = reader.tokenizer
    prompt_ids = tokenizer(prompt_text, return_tensors="pt")["input_ids"][0]
    continuation = tokenizer(raw_output, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    if continuation.numel() == 0:
        return {"status": "empty_output", "n_tokens": 0}
    full = torch.cat([prompt_ids, continuation]).unsqueeze(0).to(reader.model.device)
    attention = torch.ones_like(full)
    with torch.inference_mode():
        logits = reader.model(input_ids=full, attention_mask=attention).logits[0]
    start = int(prompt_ids.shape[0]) - 1
    forced = []
    for offset, token_id in enumerate(continuation.tolist()):
        log_probabilities = F.log_softmax(logits[start + offset].float(), dim=-1)
        forced.append({"token_id": int(token_id), "logprob": float(log_probabilities[token_id].item())})
    return {"status": "ok", "n_tokens": len(forced), "tokens": forced}


def _compare_stored(forced: dict, generation: dict) -> dict:
    if forced["status"] != "ok":
        return {"status": forced["status"], "max_abs_diff": None, "mean_abs_diff": None}
    stored_ids = generation.get("answer_token_ids") or []
    stored_logprobs = generation.get("answer_token_logprobs") or []
    produced = {row["token_id"]: row["logprob"] for row in forced["tokens"]}
    diffs = []
    matched = 0
    for token_id, stored in zip(stored_ids, stored_logprobs):
        if token_id not in produced:
            continue
        matched += 1
        diffs.append(abs(produced[token_id] - float(stored)))
    return {
        "status": "compared" if diffs else "no_overlapping_answer_tokens",
        "stored_answer_tokens": len(stored_ids),
        "matched_answer_tokens": matched,
        "teacher_forced_tokens": forced["n_tokens"],
        "max_abs_diff": max(diffs) if diffs else None,
        "mean_abs_diff": (sum(diffs) / len(diffs)) if diffs else None,
        "stored_truncated": bool(generation.get("truncated")),
        "stored_generated_tokens": generation.get("generated_tokens"),
    }


def validate_confidence(reader, rows: list[dict]) -> dict:
    by_id = {}
    for row in rows:
        if row["system"] == "sequential":
            by_id[row["question_id"]] = row
    selected = [by_id[question_id] for question_id in VALIDATION_IDS if question_id in by_id]
    comparisons = []
    for row in selected:
        generation = row["trajectory"]["hops"][0]["generation"]
        forced = _teacher_force(reader, generation["prompt_text"], generation.get("raw_output") or "")
        compared = _compare_stored(forced, generation)
        compared["question_id"] = row["question_id"]
        compared["prediction"] = generation.get("parsed_answer")
        comparisons.append(compared)
        print("confidence", row["question_id"], compared["status"], compared.get("max_abs_diff"))
    diffs = [row["max_abs_diff"] for row in comparisons if row.get("max_abs_diff") is not None]
    return {
        "n_requested": len(VALIDATION_IDS),
        "n_compared": len(diffs),
        "max_abs_diff": max(diffs) if diffs else None,
        "mean_of_max_abs_diff": (sum(diffs) / len(diffs)) if diffs else None,
        "rows": comparisons,
    }


def _passages_from_retrieved(retrieved: list[dict]) -> list[dict]:
    return [{"title": item["title"], "text": item["text"]} for item in retrieved]


def run_recovery(reader, retriever, examples: dict, original_rows: list[dict], depth: int) -> list[dict]:
    sequential = {row["question_id"]: row for row in original_rows if row["system"] == "sequential"}
    reader.prompt_version = "reader_v1"
    written = []
    for question_id, example in examples.items():
        source = sequential[question_id]
        hop = source["trajectory"]["hops"][0]
        question = hop["question"]
        view = example.inference_view()
        scored = retriever.score(question, view["paragraphs"])
        original_ids = [item["idx"] for item in hop["retrieved"]]
        interventions = {
            "additional_bm25": [],
            "reduced_dense": [],
        }
        for idx in scored.bm25_order:
            if idx not in original_ids:
                interventions["additional_bm25"].append(idx)
            if len(interventions["additional_bm25"]) == depth:
                break
        if scored.dense_order:
            interventions["reduced_dense"] = scored.dense_order[:1]
        by_idx = {paragraph["idx"]: paragraph for paragraph in view["paragraphs"]}
        for name, extra_ids in interventions.items():
            if name == "additional_bm25":
                passages = _passages_from_retrieved(hop["retrieved"])
                for idx in extra_ids:
                    paragraph = by_idx[idx]
                    passages.append({"title": paragraph["title"], "text": paragraph["text"]})
            else:
                passages = [
                    {"title": by_idx[idx]["title"], "text": by_idx[idx]["text"]} for idx in extra_ids
                ]
            revised = reader.answer(question, passages)
            state = usable_answer(revised)
            record = {
                "question_id": question_id,
                "intervention": name,
                "revised_answer": revised.parsed_answer,
                "answer_state": state,
                "seconds": revised.seconds,
                "second_hop_attempted": False,
            }
            if state == "valid":
                second_question = resolve_subquestion(view["subquestions"][1], {1: revised.parsed_answer})
                selected = retriever.score(second_question, view["paragraphs"]).top("dense", depth)
                second = reader.answer(second_question, [item.as_prompt_passage() for item in selected])
                record["second_hop_attempted"] = True
                record["second_question"] = second_question
                record["final_answer"] = second.parsed_answer
                record["seconds"] += second.seconds
            else:
                record["final_answer"] = "insufficient evidence"
            original_scores = score_trajectory(example, _trajectory_from_original(source, record, revised), depth)
            record["revised_hop1_exact_match"] = original_scores["hops"][0]["exact_match"]
            record["revised_final_exact_match"] = original_scores["final_exact_match"]
            record["original_hop1_exact_match"] = source["scores"]["hops"][0]["exact_match"]
            record["original_final_exact_match"] = source["scores"]["final_exact_match"]
            written.append(record)
            print("recovery", name, question_id, record["revised_answer"][:80])
    return written


def _trajectory_from_original(source: dict, record: dict, revised) -> dict:
    hop = dict(source["trajectory"]["hops"][0])
    generation = revised.as_dict()
    hop["generation"] = generation
    trajectory = {
        "system": "sequential",
        "uses_gold": False,
        "evidence_policy": "hop_local",
        "retrieval_method": "dense",
        "terminated": record["answer_state"] != "valid",
        "second_hop_attempted": record["second_hop_attempted"],
        "final_prediction": record["final_answer"],
        "hops": [hop],
    }
    if record["second_hop_attempted"]:
        trajectory["hops"].append(
            {
                "hop": 2,
                "question": record["second_question"],
                "retrieved": [],
                "retrieval_scores": None,
                "generation": {
                    "parsed_answer": record["final_answer"],
                    "parse_ok": True,
                    "abstained": is_abstention(record["final_answer"]),
                },
            }
        )
    return trajectory


def _transition_summary(rows: list[dict]) -> dict:
    summary = {}
    for name in ("additional_bm25", "reduced_dense"):
        subset = [row for row in rows if row["intervention"] == name]
        corrections = regressions = 0
        for row in subset:
            old = row["original_hop1_exact_match"]
            new = row["revised_hop1_exact_match"]
            if old == 0 and new == 1:
                corrections += 1
            if old == 1 and new == 0:
                regressions += 1
        summary[name] = {
            "n": len(subset),
            "hop1_em": sum(row["revised_hop1_exact_match"] for row in subset) / len(subset),
            "final_em": sum(row["revised_final_exact_match"] for row in subset) / len(subset),
            "exact_match_corrections": corrections,
            "exact_match_regressions": regressions,
            "net_exact_match": corrections - regressions,
        }
    return summary


def run_nli(config, examples: dict, original_rows: list[dict]) -> dict:
    import torch

    tokenizer, model, label_to_id, revision = load_nli(config["nli"]["model_id"], config["nli"]["revision"])
    if torch.cuda.is_available():
        model.to("cuda")
    annotations = {}
    ann_path = REPO_ROOT / "artifacts" / "tables" / "pilot_annotations.csv"
    if ann_path.exists():
        import csv

        with ann_path.open(encoding="utf-8") as handle:
            annotations = {row["question_id"]: row for row in csv.DictReader(handle)}
    scored = []
    for row in original_rows:
        if row["system"] != "sequential":
            continue
        hop = row["trajectory"]["hops"][0]
        answer = hop["generation"]["parsed_answer"]
        if usable_answer(hop["generation"]) != "valid":
            scored.append({"question_id": row["question_id"], "status": "not_applicable", "reason": usable_answer(hop["generation"])})
            continue
        proposition = proposition_from_question_answer(hop["question"], answer)
        passage_scores = []
        for passage in hop["retrieved"]:
            premise = format_passage(passage.get("title") or "", passage.get("text") or "")
            passage_scores.append(score_entailment(tokenizer, model, label_to_id, premise, proposition))
        best = max(passage_scores, key=lambda item: item["entailment"]) if passage_scores else None
        label = annotations.get(row["question_id"], {})
        scored.append(
            {
                "question_id": row["question_id"],
                "status": "scored",
                "proposition": proposition,
                "max_entailment": None if best is None else best["entailment"],
                "max_contradiction": None if best is None else best["contradiction"],
                "neutral_at_max_entailment": None if best is None else best["neutral"],
                "any_truncated": any(item["truncated"] for item in passage_scores),
                "exact_match": row["scores"]["hops"][0]["exact_match"],
                "semantic_correctness": label.get("semantic_correctness"),
            }
        )
        print("nli", row["question_id"], None if best is None else round(best["entailment"], 3))
    return {"model_revision": revision, "rows": scored}


def _auroc(rows: list[dict], label_key: str) -> dict:
    usable = [row for row in rows if row.get("status") == "scored" and row.get(label_key) in {"correct", "incorrect", 0, 1, "0", "1"}]
    labels = []
    scores = []
    for row in usable:
        raw = row[label_key]
        positive = raw in {"correct", 1, "1"}
        labels.append(int(positive))
        scores.append(row["max_entailment"])
    if len(set(labels)) < 2:
        return {"n": len(labels), "auroc": None, "reason": "one class only"}
    from sklearn.metrics import roc_auc_score

    return {"n": len(labels), "auroc": float(roc_auc_score(labels, scores)), "positive_class": "correct or exact match"}


def main() -> None:
    started = time.perf_counter()
    configure_cache_env()
    config = load_config("configs/pilot.yaml")
    if not config["reader"].get("revision"):
        raise SystemExit("Reader revision is not pinned.")
    data_dir = _ensure_dataset(config)
    manifest = json.loads((REPO_ROOT / "artifacts" / "manifests" / "splits_v1.json").read_text(encoding="utf-8"))
    ids = manifest["splits"]["pilot"]["ids"]
    examples = load_examples_by_ids(data_dir / config["dataset"]["train_file"], set(ids))
    examples = {question_id: examples[question_id] for question_id in ids}
    source = REPO_ROOT / "artifacts" / "predictions" / "pilot_reader_v1_for_subject_v1.jsonl"
    if not source.exists():
        raise SystemExit(f"Original predictions are missing: {source}")
    original_rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]

    from src.generation import Reader

    reader = Reader(
        model_id=config["reader"]["model_id"],
        revision=config["reader"]["revision"],
        quantization=config["reader"]["quantization"],
        max_new_tokens=int(config["reader"]["max_new_tokens"]),
        max_context_tokens=int(config["reader"]["max_context_tokens"]),
        prompt_version="reader_v1",
    )
    reader.load()
    print("loaded reader", reader.model_revision, reader.tokenizer_revision)
    confidence = validate_confidence(reader, original_rows)
    dump_json(REPO_ROOT / "artifacts" / "metrics" / "confidence_validation.json", confidence)

    revision_tag = str(config["retrieval"].get("dense_revision") or "unpinned")[:12]
    dense = DenseEncoder(
        config["retrieval"]["dense_model"],
        config["retrieval"].get("dense_revision"),
        device="cpu",
        cache_path=REPO_ROOT / "artifacts" / "cache" / f"bge_small_{revision_tag}.npz",
    )
    retriever = QuestionRetriever(dense=dense, rrf_k=int(config["retrieval"]["rrf_k"]), include_title=True)
    reader.prompt_version = "reader_v2"
    v2_path = REPO_ROOT / "artifacts" / "predictions" / "phase2b_reader_v2.jsonl"
    if v2_path.exists():
        v2_path.unlink()
    v2_scores = []
    for question_id, example in examples.items():
        trajectory = run_sequential(
            example.inference_view(),
            retriever,
            reader,
            "dense",
            int(config["retrieval"]["depth"]),
            cache={},
            decoding={"do_sample": False, "max_new_tokens": reader.max_new_tokens},
        )
        scores = score_trajectory(example, trajectory, int(config["retrieval"]["depth"]))
        append_jsonl(v2_path, {"question_id": question_id, "prompt_version": "reader_v2", "trajectory": trajectory, "scores": scores})
        v2_scores.append(scores)
        print("reader_v2", question_id, scores["hops"][0]["prediction"][:80])
    n = len(v2_scores)
    v2_summary = {
        "n": n,
        "hop1_em": sum(row["hops"][0]["exact_match"] for row in v2_scores) / n,
        "final_em": sum(row["final_exact_match"] for row in v2_scores) / n,
        "hop1_abstentions": sum(row["hops"][0]["abstained"] for row in v2_scores),
        "terminated": sum(row["terminated"] for row in v2_scores),
        "model_revision": reader.model_revision,
    }
    dump_json(REPO_ROOT / "artifacts" / "metrics" / "phase2b_reader_v2_summary.json", v2_summary)
    print("reader_v2 summary", v2_summary)

    recovery_rows = run_recovery(reader, retriever, examples, original_rows, int(config["retrieval"]["depth"]))
    recovery_path = REPO_ROOT / "artifacts" / "predictions" / "phase2b_recovery.jsonl"
    if recovery_path.exists():
        recovery_path.unlink()
    for row in recovery_rows:
        append_jsonl(recovery_path, row)
    recovery_summary = _transition_summary(recovery_rows)
    dump_json(REPO_ROOT / "artifacts" / "metrics" / "phase2b_recovery_summary.json", recovery_summary)
    print("recovery", recovery_summary)
    dense.flush()
    del reader.model
    del reader
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    nli = run_nli(config, examples, original_rows)
    substantive = [row for row in nli["rows"] if row.get("status") == "scored"]
    nli["auroc_exact_match"] = _auroc(substantive, "exact_match")
    nli["auroc_semantic"] = _auroc(substantive, "semantic_correctness")
    dump_json(REPO_ROOT / "artifacts" / "metrics" / "phase2b_nli.json", nli)
    print("nli auroc", nli["auroc_exact_match"], nli["auroc_semantic"])
    print("wall_seconds", round(time.perf_counter() - started, 1))
    if Path("/kaggle/working").exists():
        import shutil

        archive = Path("/kaggle/working/phase2b_artifacts")
        shutil.make_archive(str(archive), "zip", REPO_ROOT / "artifacts")
        print("wrote", archive.with_suffix(".zip"))


if __name__ == "__main__":
    main()
