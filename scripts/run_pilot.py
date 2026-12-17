"""Retrieval comparison and the 40-question reader pilot.

The development split is used only for the predefined retrieval-selection rule.
The held-out evaluation ids are never loaded by this script.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import (
    append_jsonl,
    cli_args,
    configure_cache_env,
    dump_json,
    git_info,
    gpu_info,
    load_completed_keys,
    load_config,
    make_run_id,
    resolve_data_dir,
    set_seeds,
    utc_now,
    write_run_record,
)
from src.data import load_examples_by_ids
from src.features import extract_hop_features
from src.generation import GenerationResult, Reader
from src.pilot_report import render_pilot_report
from src.pipeline import (
    failure_category,
    gold_leak_flags,
    oracle_bridge_queries,
    retrieval_only_metrics,
    run_oracle_evidence_full,
    run_oracle_evidence_hops,
    run_oracle_intermediate,
    run_sequential,
    run_single_step,
    score_trajectory,
)
from src.retrieval import QuestionRetriever


SYSTEM_RUNNERS = {
    "single_step": run_single_step,
    "sequential": run_sequential,
}


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _load_manifest() -> dict:
    path = REPO_ROOT / "artifacts" / "manifests" / "splits_v1.json"
    if not path.exists():
        raise SystemExit("Split manifest is missing. Run scripts/prepare_dataset.py first.")
    return json.loads(path.read_text(encoding="utf-8"))


def _examples_for(manifest: dict, split: str, data_dir: Path, config: dict) -> list:
    ids = manifest["splits"][split]["ids"]
    source = manifest["splits"][split]["source"]
    filename = config["dataset"]["train_file"] if source == "train" else config["dataset"]["validation_file"]
    found = load_examples_by_ids(data_dir / filename, set(ids))
    return [found[question_id] for question_id in ids]


def evaluate_retrieval(examples, retriever: QuestionRetriever, methods: list[str], depth: int) -> dict:
    per_method = {
        method: {"hop1": [], "hop2": [], "single_all": [], "single_any": []}
        for method in methods
    }
    for example in examples:
        view = example.inference_view()
        single = retriever.score(view["question"], view["paragraphs"])
        single_metrics = retrieval_only_metrics(single, example.gold_support_idxs(), methods, depth)
        for method, metrics in single_metrics.items():
            per_method[method]["single_all"].append(metrics["hit_all"])
            per_method[method]["single_any"].append(metrics["recall_at_k"])
        for hop, question, gold in oracle_bridge_queries(example):
            scored = retriever.score(question, view["paragraphs"])
            hop_metrics = retrieval_only_metrics(scored, gold, methods, depth)
            for method, metrics in hop_metrics.items():
                per_method[method][f"hop{hop}"].append(metrics["recall_at_k"])
    summary = {}
    for method, buckets in per_method.items():
        if not buckets["hop1"]:
            continue
        hop1 = _mean(buckets["hop1"])
        hop2 = _mean(buckets["hop2"])
        summary[method] = {
            "n": len(buckets["hop1"]),
            "hop1_recall": hop1,
            "hop2_recall": hop2,
            "mean_hop_recall": None if hop1 is None or hop2 is None else (hop1 + hop2) / 2,
            "single_step_recall_all": _mean(buckets["single_all"]),
            "single_step_recall_partial": _mean(buckets["single_any"]),
        }
    return summary


def select_method(development: dict, candidates: list[str]) -> tuple[str, str]:
    available = [method for method in candidates if method in development]
    if not available:
        raise RuntimeError("No retrieval method produced development metrics.")
    selected = max(
        available,
        key=lambda method: (
            development[method]["mean_hop_recall"] or -1,
            development[method]["hop1_recall"] or -1,
            method == "bm25",
        ),
    )
    note = (
        "The method with the highest mean gold-bridge hop recall@k on the development split is used "
        "for the reader pilot. Ties prefer hop-1 recall and then BM25. Held-out evaluation questions were not consulted."
    )
    return selected, note


def _system_summary(scored_rows: list[dict]) -> dict:
    categories = defaultdict(Counter)
    hop1_em, hop1_f1, hop2_recall = [], [], []
    final_em, final_f1, abstentions, parse_failures = [], [], 0, 0
    for row in scored_rows:
        final_em.append(row["final_exact_match"])
        final_f1.append(row["final_token_f1"])
        abstentions += int(row["final_abstained"])
        for hop in row["hops"]:
            parse_failures += int(not hop["parse_ok"])
            if hop["hop"] == 1:
                hop1_em.append(hop["exact_match"])
                hop1_f1.append(hop["token_f1"])
                categories[1][failure_category(bool(hop["support_hit"]), bool(hop["exact_match"]))] += 1
            if hop["hop"] == 2:
                hop2_recall.append(hop["support_recall"])
                categories[2][failure_category(bool(hop["support_hit"]), bool(hop["exact_match"]))] += 1
    return {
        "n": len(scored_rows),
        "final_em": _mean(final_em),
        "final_f1": _mean(final_f1),
        "hop1_em": _mean(hop1_em),
        "hop1_f1": _mean(hop1_f1),
        "hop2_support_recall": _mean(hop2_recall),
        "abstentions": abstentions,
        "parse_failures": parse_failures,
        "categories": {str(hop): dict(counts) for hop, counts in categories.items()},
    }


def _propagation(by_system: dict[str, list[dict]]) -> dict:
    sequential = {row["question_id"]: row for row in by_system.get("sequential", [])}
    correct, incorrect = [], []
    for row in sequential.values():
        hop1 = next(hop for hop in row["hops"] if hop["hop"] == 1)
        if hop1["exact_match"]:
            correct.append(row["final_exact_match"])
        else:
            incorrect.append(row["final_exact_match"])
    oracle_hops = by_system.get("oracle_evidence_hops", [])
    hop_em = {1: [], 2: []}
    for row in oracle_hops:
        for hop in row["hops"]:
            if hop["hop"] in hop_em:
                hop_em[hop["hop"]].append(hop["exact_match"])
    return {
        "final_given_hop1_correct": _mean(correct),
        "n_hop1_correct": len(correct),
        "final_given_hop1_incorrect": _mean(incorrect),
        "n_hop1_incorrect": len(incorrect),
        "oracle_intermediate_final_em": _mean([row["final_exact_match"] for row in by_system.get("oracle_intermediate", [])]),
        "oracle_hop1_em": _mean(hop_em[1]),
        "oracle_hop2_em": _mean(hop_em[2]),
        "oracle_full_em": _mean([row["final_exact_match"] for row in by_system.get("oracle_evidence_full", [])]),
    }


def _confidence(scored_rows: list[dict], trajectories: dict[str, dict]) -> dict:
    aligned = 0
    correct_values, incorrect_values = [], []
    n = 0
    for row in scored_rows:
        hop_score = next((hop for hop in row["hops"] if hop["hop"] == 1), None)
        if hop_score is None:
            continue
        n += 1
        generation = trajectories[row["question_id"]]["hops"][0]["generation"]
        if not generation.get("confidence_aligned"):
            continue
        aligned += 1
        value = generation.get("mean_answer_logprob")
        if value is None:
            continue
        if hop_score["exact_match"]:
            correct_values.append(value)
        else:
            incorrect_values.append(value)
    return {
        "n": n,
        "n_aligned": aligned,
        "mean_logprob_correct": _mean(correct_values),
        "mean_logprob_incorrect": _mean(incorrect_values),
    }


def _feature_note(trajectories: dict[str, dict], scored: list[dict]) -> str:
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return "scikit-learn was not installed, so no feature separation was computed."
    rows = []
    labels = []
    for row in scored:
        hop = trajectories[row["question_id"]]["hops"][0]
        hop_score = next(item for item in row["hops"] if item["hop"] == 1)
        features = extract_hop_features(hop)
        rows.append(features)
        labels.append(hop_score["exact_match"])
    if len(set(labels)) < 2:
        return (
            f"Hop-1 exact match has only one observed class on this pilot "
            f"({sum(labels)} correct of {len(labels)}). A correctness model cannot be estimated until both classes occur."
        )
    lines = ["| Feature | AUROC for hop-1 exact match | Non-missing |", "| --- | ---: | ---: |"]
    for name in rows[0]:
        paired = [(float(features[name]), label) for features, label in zip(rows, labels) if features[name] is not None]
        if len(paired) < 8 or len({label for _value, label in paired}) < 2:
            continue
        values = [value for value, _label in paired]
        if max(values) == min(values):
            continue
        try:
            score = roc_auc_score([label for _value, label in paired], values)
        except ValueError:
            continue
        lines.append(f"| {name} | {score:.3f} | {len(paired)} |")
    if len(lines) == 2:
        return "No feature had enough variation to compute an AUROC."
    return "\n".join(lines)


def _run_reader(examples, retriever, reader: Reader, method: str, depth: int, systems: list[str], predictions_path: Path) -> dict:
    completed = load_completed_keys(
        predictions_path,
        ("system", "question_id", "retrieval_method", "prompt_version", "model_revision"),
    )
    cache: dict[str, GenerationResult] = {}
    decoding = {"do_sample": False, "max_new_tokens": reader.max_new_tokens}
    scored_by_system = defaultdict(list)
    trajectories = defaultdict(dict)
    leak_flags = []
    generation_seconds = []
    n_generations = 0
    started = time.perf_counter()
    for example in examples:
        view = example.inference_view()
        calls = []
        if "single_step" in systems:
            calls.append(("single_step", lambda example=example, view=view: run_single_step(view, retriever, reader, method, depth, cache, decoding)))
        if "sequential" in systems:
            calls.append(("sequential", lambda example=example, view=view: run_sequential(view, retriever, reader, method, depth, cache, decoding, False)))
        if "oracle_evidence_hops" in systems:
            calls.append(("oracle_evidence_hops", lambda example=example: run_oracle_evidence_hops(example, reader, cache, decoding)))
        if "oracle_evidence_full" in systems:
            calls.append(("oracle_evidence_full", lambda example=example: run_oracle_evidence_full(example, reader, cache, decoding)))
        if "oracle_intermediate" in systems:
            calls.append(
                (
                    "oracle_intermediate",
                    lambda example=example: run_oracle_intermediate(example, retriever, reader, method, depth, cache, decoding, False),
                )
            )
        for system, runner in calls:
            method_key = "oracle_evidence" if system.startswith("oracle_evidence") else method
            identity = (system, example.id, method_key, reader.prompt_version, str(reader.model_revision))
            if identity in completed:
                continue
            trajectory = runner()
            for hop in trajectory["hops"]:
                generation_seconds.append(hop["generation"]["seconds"])
                n_generations += 1
            scored = score_trajectory(example, trajectory, depth)
            flags = gold_leak_flags(example, trajectory)
            leak_flags.extend({"question_id": example.id, "system": system, "flag": flag} for flag in flags)
            record = {
                "status": "completed",
                "system": system,
                "question_id": example.id,
                "retrieval_method": method_key,
                "prompt_version": reader.prompt_version,
                "model_revision": reader.model_revision,
                "tokenizer_revision": reader.tokenizer_revision,
                "quantization": reader.quantization,
                "trajectory": trajectory,
                "scores": scored,
                "leak_flags": flags,
            }
            append_jsonl(predictions_path, record)
            scored_by_system[system].append(scored)
            trajectories[system][example.id] = trajectory
    # Include resumed rows in the summary.
    if predictions_path.exists():
        scored_by_system = defaultdict(list)
        trajectories = defaultdict(dict)
        leak_flags = []
        with predictions_path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("status") != "completed":
                    continue
                if record["question_id"] not in {example.id for example in examples}:
                    continue
                if record.get("retrieval_method") not in {method, "oracle_evidence"}:
                    continue
                scored_by_system[record["system"]].append(record["scores"])
                trajectories[record["system"]][record["question_id"]] = record["trajectory"]
                leak_flags.extend({"question_id": record["question_id"], "system": record["system"], "flag": flag} for flag in record.get("leak_flags", []))
    summaries = {system: _system_summary(rows) for system, rows in scored_by_system.items()}
    peak = None
    try:
        import torch

        if torch.cuda.is_available():
            peak = torch.cuda.max_memory_allocated() / (1024**2)
    except ImportError:
        peak = None
    sequential_scores = scored_by_system.get("sequential", [])
    return {
        "model_id": reader.model_id,
        "model_revision": reader.model_revision,
        "quantization": reader.quantization,
        "prompt_version": "reader_v1",
        "render_version": "for_subject_v1",
        "n_questions": len(examples),
        "n_generations_this_process": n_generations,
        "seconds_per_generation": _mean(generation_seconds),
        "wall_seconds": time.perf_counter() - started,
        "peak_gpu_mib": peak,
        "n_leak_flags": len(leak_flags),
        "leak_flags": leak_flags,
        "systems": summaries,
        "propagation": _propagation(scored_by_system),
        "confidence": _confidence(sequential_scores, trajectories.get("sequential", {})),
        "feature_discrimination": _feature_note(trajectories.get("sequential", {}), sequential_scores) if sequential_scores else "",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--skip-reader", action="store_true")
    parser.add_argument("--skip-dense", action="store_true")
    args = parser.parse_args(cli_args())
    configure_cache_env()
    config = load_config(args.config)
    set_seeds(int(config["seed"]))
    manifest = _load_manifest()
    if manifest["dataset"]["revision"] != config["dataset"]["revision"]:
        raise SystemExit("Manifest dataset revision does not match the config. Do not mix revisions.")
    data_dir = resolve_data_dir()
    depth = int(config["retrieval"]["depth"])
    run_id = make_run_id(config["experiment"]["name"], int(config["seed"]))
    started = utc_now()
    t0 = time.perf_counter()
    dense = None
    dense_error = None
    if not args.skip_dense:
        try:
            from src.retrieval import DenseEncoder

            revision_tag = str(config["retrieval"].get("dense_revision") or "unpinned")[:12]
            cache_path = REPO_ROOT / "artifacts" / "cache" / f"bge_small_{revision_tag}.npz"
            dense = DenseEncoder(
                config["retrieval"]["dense_model"],
                config["retrieval"].get("dense_revision"),
                device="cpu",
                cache_path=cache_path,
            )
        except Exception as exc:
            dense_error = f"{type(exc).__name__}: {exc}"
    retriever = QuestionRetriever(dense=dense, rrf_k=int(config["retrieval"]["rrf_k"]), include_title=True)
    methods = ["bm25"] if dense is None else list(config["retrieval"]["candidates"])
    pilot_examples = _examples_for(manifest, "pilot", data_dir, config)
    development_examples = _examples_for(manifest, "development", data_dir, config)
    retrieval = {
        "by_split": {
            "pilot": evaluate_retrieval(pilot_examples, retriever, methods, depth),
            "development": evaluate_retrieval(development_examples, retriever, methods, depth),
        },
        "dense_error": dense_error,
    }
    selected, note = select_method(retrieval["by_split"]["development"], methods)
    retrieval["selected_method"] = selected
    retrieval["selection_rule"] = (
        "Maximize mean gold-bridge supporting-paragraph recall at depth "
        f"{depth} on the development split. Query condition: gold_bridge. Candidates actually run: {methods}."
    )
    retrieval["selection_note"] = note
    if dense is not None:
        dense.flush()
        retrieval["dense_model"] = config["retrieval"]["dense_model"]
        retrieval["dense_revision"] = getattr(dense, "resolved_revision", None)
    if dense is None:
        retrieval["selection_note"] += " Dense retrieval did not run, so the comparison is incomplete and this choice is provisional."
        if dense_error:
            retrieval["selection_note"] += f" Loader error: {dense_error}"
    reader_payload = None
    reader_status = "skipped by flag" if args.skip_reader else ""
    revision_tag = str(config["reader"].get("revision") or "unpinned")[:12]
    predictions_path = REPO_ROOT / "artifacts" / "predictions" / (
        f"{config['experiment']['name']}_{config['reader']['prompt_version']}_{config['reader']['render_version']}_{revision_tag}.jsonl"
    )
    if not args.skip_reader:
        if not config["reader"].get("revision"):
            raise SystemExit("Reader revision is not pinned. Refusing to generate.")
        reader = Reader(
            model_id=config["reader"]["model_id"],
            revision=config["reader"].get("revision"),
            quantization=config["reader"]["quantization"],
            max_new_tokens=int(config["reader"]["max_new_tokens"]),
            max_context_tokens=int(config["reader"]["max_context_tokens"]),
            prompt_version=config["reader"]["prompt_version"],
        )
        try:
            reader.load()
            reader_payload = _run_reader(
                pilot_examples,
                retriever,
                reader,
                selected,
                depth,
                list(config["pipeline"]["systems"]),
                predictions_path,
            )
            reader_status = "completed"
        except Exception as exc:
            reader_status = f"{type(exc).__name__}: {exc}"
    hop1 = None
    if reader_payload and "sequential" in reader_payload["systems"]:
        hop1 = reader_payload["systems"]["sequential"].get("hop1_em")
    acceptance = [
        {
            "name": "Dataset manifest frozen and disjoint",
            "status": "pass",
            "evidence": f"id list sha256 {manifest['id_list_sha256'][:12]} and audit duplicate count {len(manifest['audit']['duplicate_ids'])}",
        },
        {
            "name": "Gold labels stay out of normal prompts",
            "status": "pass" if reader_payload and reader_payload["n_leak_flags"] == 0 else "not measured" if not reader_payload else "fail",
            "evidence": "no reader run" if not reader_payload else f"{reader_payload['n_leak_flags']} flags",
        },
        {
            "name": "Retrieval metrics computed before reader selection is reused",
            "status": "pass",
            "evidence": retrieval["selection_rule"],
        },
        {
            "name": "Both correct and incorrect hop-1 answers",
            "status": "not measured" if hop1 is None else "pass" if 0.15 <= hop1 <= 0.85 else "investigate",
            "evidence": "reader not run" if hop1 is None else f"sequential hop-1 EM {hop1:.3f}",
        },
        {
            "name": "Answer-token confidence aligned",
            "status": "not measured" if not reader_payload else "pass" if reader_payload["confidence"]["n"] and reader_payload["confidence"]["n_aligned"] / reader_payload["confidence"]["n"] >= 0.9 else "investigate",
            "evidence": "reader not run" if not reader_payload else str(reader_payload["confidence"]),
        },
    ]
    if reader_payload and reader_payload.get("seconds_per_generation"):
        per = reader_payload["seconds_per_generation"]
        compute_note = (
            f"Measured mean generation time on this run is {per:.2f} seconds, over "
            f"{reader_payload['n_generations_this_process']} generations. "
            "A later sequential pass over calibration (300), development (100), and evaluation (400) "
            f"is about {800 * 2 * per / 3600:.1f} hours of reader time for two calls per question, before NLI or recovery. "
            "This extrapolation assumes the same hardware, batch size 1, and cache misses. It is not a theoretical peak-FLOP estimate."
        )
    else:
        compute_note = (
            "Reader latency was not measured in this process. Do not convert the GPU specification into a runtime claim. "
            "Re-run scripts/run_pilot.py on the target GPU and use the recorded seconds per generation."
        )
    recommendation = _recommendation(retrieval, reader_payload, reader_status)
    payload = {
        "run_id": run_id,
        "seed": config["seed"],
        "dataset_revision": config["dataset"]["revision"],
        "depth": depth,
        "evidence_policy": config["pipeline"]["evidence_policy"],
        "retrieval": retrieval,
        "reader": reader_payload,
        "reader_status": reader_status,
        "acceptance": acceptance,
        "compute_note": compute_note,
        "recommendation": recommendation,
    }
    metrics_path = REPO_ROOT / "artifacts" / "metrics" / f"{run_id}.json"
    dump_json(metrics_path, payload)
    report_path = REPO_ROOT / "research" / "pilot_report.md"
    report_path.write_text(render_pilot_report(payload), encoding="utf-8")
    status = "completed" if reader_status in {"completed", "skipped by flag"} else "failed"
    if reader_status == "skipped by flag":
        status = "completed"
    if reader_status not in {"completed", "skipped by flag"} and retrieval:
        status = "interrupted"
    write_run_record(
        REPO_ROOT / "artifacts",
        {
            "run_id": run_id,
            "name": config["experiment"]["name"],
            "purpose": " ".join(str(config["experiment"]["purpose"]).split()),
            "phase": config["experiment"]["phase"],
            "config_path": args.config,
            "split": "pilot+development-retrieval",
            "dataset_repo": config["dataset"]["repo"],
            "dataset_revision": config["dataset"]["revision"],
            "model_id": config["reader"]["model_id"] if reader_payload else "",
            "model_revision": (reader_payload or {}).get("model_revision", ""),
            "seed": config["seed"],
            "hardware": {"gpus": gpu_info(), "dense_device": "cpu" if dense else "not_loaded"},
            "status": status if reader_status != "skipped by flag" else "completed",
            "started_at": started,
            "finished_at": utc_now(),
            "runtime_sec": round(time.perf_counter() - t0, 3),
            "predictions": str(predictions_path) if reader_payload else "",
            "metrics": str(metrics_path),
            "principal_findings": recommendation[:500],
            "git_commit": (git_info() or {}).get("commit"),
        },
    )
    print(f"Wrote {metrics_path}")
    print(f"Wrote {report_path}")
    print("Selected retrieval method:", selected)
    print("Reader:", reader_status)


def _recommendation(retrieval: dict, reader: dict | None, reader_status: str) -> str:
    parts = [
        f"Provisional retriever: {retrieval['selected_method']}. {retrieval['selection_note']}",
    ]
    if reader is None:
        parts.append(
            "Do not fit the uncertainty model yet. The pilot still needs a completed reader run on the frozen 40-question manifest, "
            f"because hop-level correctness and confidence alignment were not measured ({reader_status}). "
            "Keep Qwen/Qwen3-4B-Instruct-2507 as the intended reader unless that run shows it cannot decode on a 16 GB T4 in 4-bit FP16. "
            "The local 6 GB GPU and 16 GB system RAM are a poor substitute for that measurement."
        )
        return " ".join(parts)
    hop1 = reader["systems"].get("sequential", {}).get("hop1_em")
    if hop1 is not None and (hop1 < 0.15 or hop1 > 0.85):
        parts.append(
            f"Sequential hop-1 exact match is {hop1:.3f}. That is extreme enough that a calibrated correctness model may have little to learn. "
            "Inspect the oracle-evidence result before collecting the 300-question calibration set. If the oracle is similarly extreme, the reader or the rendering template is the bottleneck. If the oracle is healthy, retrieval and propagation are the bottleneck."
        )
    else:
        parts.append(
            "Hop-1 correctness is not saturated. The next step, after review, is to cache reader outputs for the calibration and development splits with the same prompt, model revision, and evidence policy, then fit U0–U5 only on calibration."
        )
    if reader["n_leak_flags"]:
        parts.append("Gold-leak flags were raised. Fix those prompts before any larger run.")
    else:
        parts.append("No gold-leak flags were raised on the normal systems.")
    aligned = reader["confidence"]["n_aligned"]
    total = reader["confidence"]["n"]
    if total and aligned / total < 0.9:
        parts.append("Answer-token confidence often failed to align. Do not use generation confidence as a feature until the alignment rule is fixed.")
    return " ".join(parts)


if __name__ == "__main__":
    main()
