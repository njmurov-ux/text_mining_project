"""Evaluate the Phase 4 recovery policies from the cached trajectories."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import dump_json
from src.evaluation import exact_match, token_f1
from src.phase3 import connected_group_ids, grouped_resample_indices
from src.phase3b import bridge_usability
from src.phase4 import calibrated_probability, choose_trajectory, corrected_prompt_version, final_output_state, intervene

OUT = REPO_ROOT / "artifacts" / "phase4"
PHASE3B = REPO_ROOT / "artifacts" / "phase3b"
SEED = 20261217
DRAWS = 2000
BOOTSTRAP = 5000


def load_jsonl(path: Path) -> dict[str, dict]:
    rows = {}
    for line in path.open(encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            rows[row["question_id"]] = row
    return rows


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def logit_of(hop: dict) -> float:
    return float(hop["features_preview"]["sufficiency_logit"])


def raw_of(hop: dict) -> float:
    return float(hop["evidence_sufficiency"]["score"])


def references_for(record: dict) -> list[str]:
    evaluation = record["evaluation"]
    # Final references are not stored as a list. Recompute from the saved final score
    # only as a fallback; the caller passes dataset references when available.
    return []


def score_record(record: dict, refs: list[str]) -> dict:
    final = record.get("final_prediction") or ""
    if record.get("terminated"):
        final = "insufficient evidence"
    generation = record["hops"][-1]["generation"]
    return {
        "final_prediction": final,
        "em": int(exact_match(final, refs)),
        "f1": float(token_f1(final, refs)),
        "state": final_output_state(generation) if not record.get("terminated") else bridge_usability(
            record["hops"][0]["generation"].get("parsed_answer"),
            bool(record["hops"][0]["generation"].get("parse_ok")),
            bool(record["hops"][0]["generation"].get("truncated")),
        ),
        "prompt_version": corrected_prompt_version(generation),
    }


def paired_interval(left: np.ndarray, right: np.ndarray, groups: list[str]) -> dict:
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(BOOTSTRAP):
        take = grouped_resample_indices(groups, rng)
        diffs.append(float(right[take].mean() - left[take].mean()))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {
        "difference": float(right.mean() - left.mean()),
        "difference_pp": float(100 * (right.mean() - left.mean())),
        "ci95": [float(lo), float(hi)],
        "ci95_pp": [float(100 * lo), float(100 * hi)],
        "draws": BOOTSTRAP,
        "seed": SEED,
    }


def reliability(probability: np.ndarray, labels: np.ndarray, bins: int = 5) -> list[dict]:
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for index in range(bins):
        if index == bins - 1:
            mask = (probability >= edges[index]) & (probability <= edges[index + 1])
        else:
            mask = (probability >= edges[index]) & (probability < edges[index + 1])
        rows.append(
            {
                "bin": index,
                "n": int(mask.sum()),
                "mean_probability": None if not mask.any() else float(probability[mask].mean()),
                "observed": None if not mask.any() else float(labels[mask].mean()),
            }
        )
    return rows


def main() -> None:
    spec = load_json(OUT / "phase4_model_spec.json")
    delta = float(spec["hop2_delta"])
    trajectories = {
        "R00": load_jsonl(PHASE3B / "phase3b_baseline_predictions.jsonl"),
        "R10": load_jsonl(PHASE3B / "phase3b_recovery_predictions.jsonl"),
        "R01": load_jsonl(OUT / "phase4_r01_predictions.jsonl"),
        "R11": load_jsonl(OUT / "phase4_r11_predictions.jsonl"),
    }
    ids = list(trajectories["R00"])
    if any(set(rows) != set(ids) for rows in trajectories.values()):
        raise SystemExit("Trajectory files do not cover the same development ids.")
    groups_map = connected_group_ids(ids)
    groups = [groups_map[qid] for qid in ids]

    hop1_labels = {
        row["question_id"]: row["validated_evidence"]
        for row in csv.DictReader((PHASE3B / "phase3b_validated_annotations.csv").open(encoding="utf-8"))
        if row["dataset"] == "development"
    }
    hop2_base = {}
    hop1_recovery = {}
    for row in csv.DictReader((PHASE3B / "phase3b_annotations.csv").open(encoding="utf-8")):
        if row["dataset"] == "development" and row["hop"] == "2":
            hop2_base[row["question_id"]] = row["revised_evidence"] or row["original_evidence"]
        if row["dataset"] == "development_recovery" and row["hop"] == "1":
            hop1_recovery[row["question_id"]] = row["revised_evidence"] or row["original_evidence"]

    recovery_labels = {}
    for index in range(9):
        for row in load_json(OUT / "_hop2_packets" / f"labels_{index}.json"):
            recovery_labels[(row["question_id"], row["trajectory"])] = row
    r10_labels = {row["question_id"]: row for row in load_json(OUT / "_hop2_packets" / "r10_ordinary_labels.json")}

    semantic = {}
    for index in range(4):
        for row in load_json(OUT / "_semantic_packets" / f"labels_{index}.json"):
            semantic[row["answer_id"]] = row

    questions = {}
    for line in Path(r"D:\text_mining_cache\musique\musique_ans_v1.0_train.jsonl").open(encoding="utf-8"):
        row = json.loads(line)
        if row["id"] in trajectories["R00"]:
            questions[row["id"]] = row

    def hop2_label(qid: str, trajectory: str) -> str:
        record = trajectories[trajectory][qid]
        if len(record["hops"]) < 2:
            return ""
        if trajectory == "R00":
            return hop2_base[qid]
        if trajectory == "R10":
            base = trajectories["R00"][qid]
            same = (
                len(base["hops"]) > 1
                and base["hops"][1]["question"] == record["hops"][1]["question"]
                and [p["global_id"] for p in base["hops"][1]["retrieved"]] == [p["global_id"] for p in record["hops"][1]["retrieved"]]
            )
            return hop2_base[qid] if same else r10_labels[qid]["label"]
        if record.get("same_context_as_ordinary"):
            parent = "R00" if trajectory == "R01" else "R10"
            return hop2_label(qid, parent)
        return recovery_labels[(qid, trajectory)]["label"]

    def hop1_label(qid: str, trajectory: str) -> str:
        if trajectory in {"R00", "R01"}:
            return hop1_labels[qid]
        parent = trajectories["R10"][qid]
        if parent["hops"][0].get("same_context_as_baseline"):
            return hop1_labels[qid]
        return hop1_recovery[qid]

    scored = {name: {} for name in trajectories}
    for name, rows in trajectories.items():
        for qid, record in rows.items():
            refs = [questions[qid]["answer"], *(questions[qid].get("answer_aliases") or [])]
            item = score_record(record, refs)
            answer_id = f"{qid}::{item['final_prediction']}"
            item["semantic"] = semantic[answer_id]["label"]
            item["hop1_evidence"] = hop1_label(qid, name)
            item["hop2_evidence"] = hop2_label(qid, name)
            scored[name][qid] = item

    decisions = []
    for qid in ids:
        base = trajectories["R00"][qid]
        recovered = trajectories["R10"][qid]
        p1 = calibrated_probability(spec, logit_of(base["hops"][0]), 1)
        raw1 = raw_of(base["hops"][0])
        row = {
            "question_id": qid,
            "group_id": groups_map[qid],
            "hop1_raw": raw1,
            "hop1_s1": p1,
            "hop1_intervene_p5": int(intervene(p1)),
            "hop1_intervene_raw": int(raw1 < 0.5),
        }
        parent_name = "R10" if intervene(p1) else "R00"
        parent = trajectories[parent_name][qid]
        if len(parent["hops"]) > 1:
            p2 = calibrated_probability(spec, logit_of(parent["hops"][1]), 2, delta)
            p2_plain = calibrated_probability(spec, logit_of(parent["hops"][1]), 2, 0.0)
            raw2 = raw_of(parent["hops"][1])
            row.update({"hop2_reached_p5": 1, "hop2_raw": raw2, "hop2_s1": p2_plain, "hop2_s1_adjusted": p2, "hop2_intervene_p5": int(intervene(p2))})
        else:
            row.update({"hop2_reached_p5": 0, "hop2_raw": "", "hop2_s1": "", "hop2_s1_adjusted": "", "hop2_intervene_p5": 0})
        if len(base["hops"]) > 1:
            p2 = calibrated_probability(spec, logit_of(base["hops"][1]), 2, delta)
            row["hop2_intervene_p4"] = int(intervene(p2))
            row["hop2_s1_adjusted_r00"] = p2
        else:
            row["hop2_intervene_p4"] = 0
            row["hop2_s1_adjusted_r00"] = ""
        decisions.append(row)
    decision_by_id = {row["question_id"]: row for row in decisions}

    def policy_trajectory(qid: str, policy: str) -> str:
        row = decision_by_id[qid]
        base = trajectories["R00"][qid]
        recovered = trajectories["R10"][qid]
        if policy == "P0":
            return "R00"
        if policy == "P1":
            return "R11" if len(recovered["hops"]) > 1 else "R10"
        if policy == "P3":
            return "R10" if row["hop1_intervene_p5"] else "R00"
        if policy == "P4":
            if len(base["hops"]) < 2:
                return "R00"
            return "R01" if row["hop2_intervene_p4"] else "R00"
        if policy == "P5":
            chosen = {
                "R00": base,
                "R10": recovered,
                "R01": trajectories["R01"][qid],
                "R11": trajectories["R11"][qid],
            }
            return choose_trajectory(bool(row["hop1_intervene_p5"]), bool(row["hop2_intervene_p5"]), chosen)
        raise KeyError(policy)

    policies = ["P0", "P1", "P3", "P4", "P5"]
    chosen = {policy: {qid: policy_trajectory(qid, policy) for qid in ids} for policy in policies}

    # Diagnostic policies use the same trajectory rule with a different score.
    def diagnostic_choice(qid: str, kind: str) -> str:
        base = trajectories["R00"][qid]
        recovered = trajectories["R10"][qid]
        if kind == "raw":
            hop1 = raw_of(base["hops"][0]) < 0.5
        else:
            hop1 = intervene(calibrated_probability(spec, logit_of(base["hops"][0]), 1))
        parent = recovered if hop1 else base
        hop2 = False
        if len(parent["hops"]) > 1:
            if kind == "raw":
                hop2 = raw_of(parent["hops"][1]) < 0.5
            elif kind == "s1":
                hop2 = intervene(calibrated_probability(spec, logit_of(parent["hops"][1]), 2, 0.0))
            else:
                hop2 = intervene(calibrated_probability(spec, logit_of(parent["hops"][1]), 2, delta))
        mapping = {"R00": base, "R10": recovered, "R01": trajectories["R01"][qid], "R11": trajectories["R11"][qid]}
        return choose_trajectory(hop1, hop2, mapping)

    diagnostics = {
        "raw_cutoff": {qid: diagnostic_choice(qid, "raw") for qid in ids},
        "s1_unadjusted": {qid: diagnostic_choice(qid, "s1") for qid in ids},
        "s1_adjusted": {qid: diagnostic_choice(qid, "adjusted") for qid in ids},
    }

    run = load_json(OUT / "phase4_run_manifest.json")
    phase3b_run = load_json(PHASE3B / "phase3b_run_manifest.json")
    hop1_rerank_mean = float(phase3b_run["stats"]["rerank_seconds"]) / 100.0
    sufficiency_mean = float(run["stats"]["sufficiency_seconds"]) / float(run["stats"]["sufficiency_calls"])
    hop2_rerank = {}
    for name in ("R01", "R11"):
        for qid, record in trajectories[name].items():
            if len(record["hops"]) > 1:
                hop2_rerank[(qid, name)] = float(record["hops"][1].get("rerank_seconds") or 0)

    def costs(qid: str, trajectory: str, uncertainty_hops: int) -> dict:
        record = trajectories[trajectory][qid]
        reader = sum(float(hop["generation"].get("seconds") or 0) for hop in record["hops"])
        rerank = 0.0
        interventions = 0
        if trajectory in {"R10", "R11"}:
            interventions += 1
            rerank += hop1_rerank_mean
        if trajectory in {"R01", "R11"} and len(record["hops"]) > 1:
            interventions += 1
            rerank += hop2_rerank.get((qid, trajectory), 0.0)
        sufficiency = 0
        sufficiency_seconds = 0.0
        if uncertainty_hops:
            sufficiency = min(uncertainty_hops, len(record["hops"]))
            for hop in record["hops"][:sufficiency]:
                stored = hop.get("sufficiency_seconds")
                sufficiency_seconds += float(stored) if stored is not None else sufficiency_mean
        retrieval = len(record["hops"]) + interventions
        return {
            "interventions": interventions,
            "reader_calls": len(record["hops"]),
            "sufficiency_calls": sufficiency,
            "retrieval_calls": retrieval,
            "rerank_calls": interventions,
            "runtime": reader + rerank + sufficiency_seconds,
        }

    # P3 decides only at hop 1. P4 and P5 score every reached hop.
    uncertainty_hops = {"P0": 0, "P1": 0, "P3": 1, "P4": 2, "P5": 2}

    def summarize_policy(mapping: dict[str, str], hops_scored: int) -> dict:
        em = np.array([scored[mapping[qid]][qid]["em"] for qid in ids], dtype=float)
        f1 = np.array([scored[mapping[qid]][qid]["f1"] for qid in ids], dtype=float)
        semantic_ok = np.array([scored[mapping[qid]][qid]["semantic"] == "correct" for qid in ids], dtype=float)
        cost_rows = [costs(qid, mapping[qid], hops_scored) for qid in ids]
        labels = [scored[mapping[qid]][qid]["semantic"] for qid in ids]
        return {
            "final_em": float(em.mean()),
            "final_f1": float(f1.mean()),
            "semantic_accuracy": float(semantic_ok.mean()),
            "interventions_per_question": float(np.mean([row["interventions"] for row in cost_rows])),
            "runtime_per_question": float(np.mean([row["runtime"] for row in cost_rows])),
            "reader_calls": int(sum(row["reader_calls"] for row in cost_rows)),
            "sufficiency_calls": int(sum(row["sufficiency_calls"] for row in cost_rows)),
            "retrieval_calls": int(sum(row["retrieval_calls"] for row in cost_rows)),
            "rerank_calls": int(sum(row["rerank_calls"] for row in cost_rows)),
            "semantic_counts": dict(Counter(labels)),
            "em_failures_semantically_correct": int(sum(
                scored[mapping[qid]][qid]["em"] == 0 and scored[mapping[qid]][qid]["semantic"] == "correct"
                for qid in ids
            )),
            "em_vector": em,
            "f1_vector": f1,
            "semantic_vector": semantic_ok,
        }

    summaries = {policy: summarize_policy(chosen[policy], uncertainty_hops[policy]) for policy in policies}
    diagnostic_summaries = {name: summarize_policy(mapping, 2) for name, mapping in diagnostics.items()}

    # Random policy matched to P5.
    p5_h1 = sum(decision_by_id[qid]["hop1_intervene_p5"] for qid in ids)
    p5_h2 = sum(decision_by_id[qid]["hop2_intervene_p5"] for qid in ids)
    p_h1 = p5_h1 / len(ids)
    reach_prob = []
    for qid in ids:
        reach0 = len(trajectories["R00"][qid]["hops"]) > 1
        reach1 = len(trajectories["R10"][qid]["hops"]) > 1
        reach_prob.append((1 - p_h1) * reach0 + p_h1 * reach1)
    expected_reach = float(sum(reach_prob))
    p_h2 = 0.0 if expected_reach == 0 else p5_h2 / expected_reach
    if p_h2 > 1:
        raise SystemExit(f"Matched hop-2 probability exceeds 1: {p_h2}")

    def mixture(qid: str) -> dict:
        reach0 = len(trajectories["R00"][qid]["hops"]) > 1
        reach1 = len(trajectories["R10"][qid]["hops"]) > 1
        weights = {
            "R00": (1 - p_h1) * ((1 - p_h2) if reach0 else 1),
            "R01": (1 - p_h1) * (p_h2 if reach0 else 0),
            "R10": p_h1 * ((1 - p_h2) if reach1 else 1),
            "R11": p_h1 * (p_h2 if reach1 else 0),
        }
        em = sum(weights[name] * scored[name][qid]["em"] for name in weights)
        f1 = sum(weights[name] * scored[name][qid]["f1"] for name in weights)
        semantic_ok = sum(weights[name] * (scored[name][qid]["semantic"] == "correct") for name in weights)
        interventions = p_h1 + reach_prob[ids.index(qid)] * p_h2
        runtime = sum(weights[name] * costs(qid, name, 0)["runtime"] for name in weights)
        return {"em": em, "f1": f1, "semantic": semantic_ok, "interventions": interventions, "runtime": runtime}

    random_exact = [mixture(qid) for qid in ids]
    rng = np.random.default_rng(SEED)
    random_em = []
    random_f1 = []
    random_semantic = []
    random_interventions = []
    for _ in range(DRAWS):
        em_draw = []
        f1_draw = []
        sem_draw = []
        intervention_draw = []
        for qid in ids:
            hop1 = bool(rng.random() < p_h1)
            parent = "R10" if hop1 else "R00"
            reached = len(trajectories[parent][qid]["hops"]) > 1
            hop2 = bool(reached and rng.random() < p_h2)
            name = choose_trajectory(hop1, hop2, {key: trajectories[key][qid] for key in trajectories})
            em_draw.append(scored[name][qid]["em"])
            f1_draw.append(scored[name][qid]["f1"])
            sem_draw.append(scored[name][qid]["semantic"] == "correct")
            intervention_draw.append(int(hop1) + int(hop2))
        random_em.append(float(np.mean(em_draw)))
        random_f1.append(float(np.mean(f1_draw)))
        random_semantic.append(float(np.mean(sem_draw)))
        random_interventions.append(float(np.mean(intervention_draw)))

    p2 = {
        "final_em": float(np.mean([row["em"] for row in random_exact])),
        "final_f1": float(np.mean([row["f1"] for row in random_exact])),
        "semantic_accuracy": float(np.mean([row["semantic"] for row in random_exact])),
        "interventions_per_question": float(np.mean([row["interventions"] for row in random_exact])),
        "runtime_per_question": float(np.mean([row["runtime"] for row in random_exact])),
        "semantic_counts_expected": None,
        "hop1_intervention_probability": p_h1,
        "hop2_intervention_probability": p_h2,
        "expected_hop1_interventions": float(p5_h1),
        "expected_hop2_interventions": float(p5_h2),
        "expected_questions_reaching_hop2": expected_reach,
        "draw_em_mean": float(np.mean(random_em)),
        "draw_em_ci95": [float(x) for x in np.quantile(random_em, [0.025, 0.975])],
        "draw_f1_mean": float(np.mean(random_f1)),
        "draw_f1_ci95": [float(x) for x in np.quantile(random_f1, [0.025, 0.975])],
        "draw_semantic_mean": float(np.mean(random_semantic)),
        "draw_semantic_ci95": [float(x) for x in np.quantile(random_semantic, [0.025, 0.975])],
        "draw_interventions_mean": float(np.mean(random_interventions)),
        "draw_interventions_ci95": [float(x) for x in np.quantile(random_interventions, [0.025, 0.975])],
        "draws": DRAWS,
        "seed": SEED,
        "adaptive_minus_random_em": float(summaries["P5"]["final_em"] - np.mean([row["em"] for row in random_exact])),
        "adaptive_minus_random_f1": float(summaries["P5"]["final_f1"] - np.mean([row["f1"] for row in random_exact])),
    }

    comparisons = {}
    p5_em = summaries["P5"]["em_vector"]
    p5_f1 = summaries["P5"]["f1_vector"]
    for other in ("P0", "P1"):
        comparisons[f"P5_minus_{other}_em"] = paired_interval(summaries[other]["em_vector"], p5_em, groups)
        comparisons[f"P5_minus_{other}_f1"] = paired_interval(summaries[other]["f1_vector"], p5_f1, groups)
        comparisons[f"P5_minus_{other}_semantic"] = paired_interval(summaries[other]["semantic_vector"], summaries["P5"]["semantic_vector"], groups)
    random_em_vector = np.array([row["em"] for row in random_exact])
    random_f1_vector = np.array([row["f1"] for row in random_exact])
    random_semantic_vector = np.array([row["semantic"] for row in random_exact])
    comparisons["P5_minus_P2_em"] = paired_interval(random_em_vector, p5_em, groups)
    comparisons["P5_minus_P2_f1"] = paired_interval(random_f1_vector, p5_f1, groups)
    comparisons["P5_minus_P2_semantic"] = paired_interval(random_semantic_vector, summaries["P5"]["semantic_vector"], groups)

    # Paired hop-2 recovery on the baseline hop-2 questions.
    hop2_pairs = []
    for qid in ids:
        if len(trajectories["R00"][qid]["hops"]) < 2:
            continue
        before = hop2_base[qid]
        after = hop2_label(qid, "R01")
        support_before = trajectories["R00"][qid]["evaluation"].get("hop2_support_recall_at_3")
        support_after = trajectories["R01"][qid]["evaluation"].get("hop2_support_recall_at_3")
        if before == "insufficient" and after == "sufficient":
            transition = "recovered"
        elif before == "insufficient" and after == "insufficient":
            transition = "unsuccessful"
        elif before == "sufficient" and after == "sufficient":
            transition = "retained"
        elif before == "sufficient" and after == "insufficient":
            transition = "regressed"
        else:
            transition = "ambiguous_context"
        hop2_pairs.append(
            {
                "question_id": qid,
                "evidence_before": before,
                "evidence_after": after,
                "transition": transition,
                "support_before": support_before,
                "support_after": support_after,
                "retrieval_failure": int(before == "insufficient" and float(support_before or 0) == 0),
                "extraction_type_failure": int(before == "insufficient" and float(support_before or 0) == 1),
                "final_em_before": scored["R00"][qid]["em"],
                "final_em_after": scored["R01"][qid]["em"],
                "final_f1_before": scored["R00"][qid]["f1"],
                "final_f1_after": scored["R01"][qid]["f1"],
                "state_before": scored["R00"][qid]["state"],
                "state_after": scored["R01"][qid]["state"],
            }
        )

    hop1_pairs = []
    failure = {
        row["question_id"]: row
        for row in csv.DictReader((PHASE3B / "phase3b_failure_analysis.csv").open(encoding="utf-8"))
    }
    for qid in ids:
        hop1_pairs.append(
            {
                "question_id": qid,
                "transition": failure[qid]["transition"],
                "retrieval_failure": int(failure[qid]["retrieval_failure"]),
                "extraction_type_failure": int(failure[qid]["extraction_type_failure"]),
                "evidence_before": failure[qid]["evidence_r0"],
                "evidence_after": failure[qid]["evidence_r1"],
            }
        )

    _write_outputs(
        ids,
        groups_map,
        trajectories,
        scored,
        decisions,
        chosen,
        summaries,
        p2,
        diagnostic_summaries,
        comparisons,
        hop2_pairs,
        hop1_pairs,
        spec,
        questions,
        semantic,
        costs,
        uncertainty_hops,
    )
    print("P0", summaries["P0"]["final_em"], "P5", summaries["P5"]["final_em"], "P1", summaries["P1"]["final_em"])
    print("random", p2["final_em"], "hop2 transitions", dict(Counter(row["transition"] for row in hop2_pairs)))


def _write_outputs(
    ids,
    groups_map,
    trajectories,
    scored,
    decisions,
    chosen,
    summaries,
    p2,
    diagnostic_summaries,
    comparisons,
    hop2_pairs,
    hop1_pairs,
    spec,
    questions,
    semantic,
    costs,
    uncertainty_hops,
) -> None:
    with (OUT / "phase4_policy_decisions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(decisions[0]))
        writer.writeheader()
        writer.writerows(decisions)

    question_rows = []
    for qid in ids:
        row = {"question_id": qid, "group_id": groups_map[qid]}
        for policy in ("P0", "P1", "P3", "P4", "P5"):
            name = chosen[policy][qid]
            item = scored[name][qid]
            row[f"{policy}_trajectory"] = name
            row[f"{policy}_em"] = item["em"]
            row[f"{policy}_f1"] = item["f1"]
            row[f"{policy}_semantic"] = item["semantic"]
            row[f"{policy}_answer"] = item["final_prediction"]
            row[f"{policy}_interventions"] = costs(qid, name, uncertainty_hops[policy])["interventions"]
        question_rows.append(row)
    with (OUT / "phase4_question_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(question_rows[0]))
        writer.writeheader()
        writer.writerows(question_rows)

    evidence_rows = []
    for qid in ids:
        for trajectory in ("R00", "R10", "R01", "R11"):
            record = trajectories[trajectory][qid]
            evidence_rows.append(
                {
                    "question_id": qid,
                    "trajectory": trajectory,
                    "hop": 1,
                    "evidence": scored[trajectory][qid]["hop1_evidence"],
                    "support_recall_at_3": record["evaluation"].get("hop1_support_recall_at_3"),
                    "annotation_status": "provisional_unless_human_reviewed",
                }
            )
            if len(record["hops"]) > 1:
                evidence_rows.append(
                    {
                        "question_id": qid,
                        "trajectory": trajectory,
                        "hop": 2,
                        "evidence": scored[trajectory][qid]["hop2_evidence"],
                        "support_recall_at_3": record["evaluation"].get("hop2_support_recall_at_3"),
                        "annotation_status": "provisional_unless_human_reviewed",
                    }
                )
    with (OUT / "phase4_evidence_annotations.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(evidence_rows[0]))
        writer.writeheader()
        writer.writerows(evidence_rows)

    answer_rows = []
    seen = set()
    for qid in ids:
        for trajectory in ("R00", "R10", "R01", "R11"):
            answer = scored[trajectory][qid]["final_prediction"]
            answer_id = f"{qid}::{answer}"
            if answer_id in seen:
                continue
            seen.add(answer_id)
            label = semantic[answer_id]
            answer_rows.append(
                {
                    "answer_id": answer_id,
                    "question_id": qid,
                    "question": questions[qid]["question"],
                    "final_answer": answer,
                    "reference_answer": questions[qid]["answer"],
                    "semantic_label": label["label"],
                    "justification": label["justification"],
                    "exact_match": scored[trajectory][qid]["em"],
                    "annotation_status": "provisional",
                }
            )
    with (OUT / "phase4_final_answer_annotations.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(answer_rows[0]))
        writer.writeheader()
        writer.writerows(answer_rows)

    failure_rows = []
    hop2_by_id = {row["question_id"]: row for row in hop2_pairs}
    for row in hop1_pairs:
        failure_rows.append({"hop": 1, **row, "final_em_change": ""})
    for row in hop2_pairs:
        failure_rows.append(
            {
                "hop": 2,
                "question_id": row["question_id"],
                "transition": row["transition"],
                "retrieval_failure": row["retrieval_failure"],
                "extraction_type_failure": row["extraction_type_failure"],
                "evidence_before": row["evidence_before"],
                "evidence_after": row["evidence_after"],
                "final_em_change": row["final_em_after"] - row["final_em_before"],
            }
        )
    failure_fields = []
    for row in failure_rows:
        for key in row:
            if key not in failure_fields:
                failure_fields.append(key)
    with (OUT / "phase4_failure_analysis.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=failure_fields)
        writer.writeheader()
        writer.writerows(failure_rows)

    with (OUT / "phase4_trajectories.jsonl").open("w", encoding="utf-8") as handle:
        for qid in ids:
            for trajectory in ("R00", "R10", "R01", "R11"):
                record = dict(trajectories[trajectory][qid])
                record["trajectory"] = trajectory
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def clean_summary(summary: dict) -> dict:
        return {key: value for key, value in summary.items() if not key.endswith("_vector")}

    metrics = {
        "label_status": "provisional",
        "policies": {name: clean_summary(summary) for name, summary in summaries.items()},
        "random_policy": p2,
        "calibration_diagnostic": {name: clean_summary(summary) for name, summary in diagnostic_summaries.items()},
        "paired_comparisons": comparisons,
        "hop2_paired_recovery": {
            "n": len(hop2_pairs),
            "transitions": dict(Counter(row["transition"] for row in hop2_pairs)),
            "support_recall_before": float(np.mean([float(row["support_before"] or 0) for row in hop2_pairs])),
            "support_recall_after": float(np.mean([float(row["support_after"] or 0) for row in hop2_pairs])),
            "final_em_before": float(np.mean([row["final_em_before"] for row in hop2_pairs])),
            "final_em_after": float(np.mean([row["final_em_after"] for row in hop2_pairs])),
            "final_f1_before": float(np.mean([row["final_f1_before"] for row in hop2_pairs])),
            "final_f1_after": float(np.mean([row["final_f1_after"] for row in hop2_pairs])),
            "abstentions_before": sum(row["state_before"] == "abstention" for row in hop2_pairs),
            "abstentions_after": sum(row["state_after"] == "abstention" for row in hop2_pairs),
            "em_gains": sum(row["final_em_after"] > row["final_em_before"] for row in hop2_pairs),
            "em_losses": sum(row["final_em_after"] < row["final_em_before"] for row in hop2_pairs),
            "retrieval_failure": {
                "n": sum(row["retrieval_failure"] for row in hop2_pairs),
                "recovered": sum(row["retrieval_failure"] and row["transition"] == "recovered" for row in hop2_pairs),
            },
            "extraction_type_failure": {
                "n": sum(row["extraction_type_failure"] for row in hop2_pairs),
                "recovered": sum(row["extraction_type_failure"] and row["transition"] == "recovered" for row in hop2_pairs),
            },
        },
        "hop1_recovery": {
            "transitions": dict(Counter(row["transition"] for row in hop1_pairs)),
            "retrieval_failure": {
                "n": sum(row["retrieval_failure"] for row in hop1_pairs),
                "recovered": sum(row["retrieval_failure"] and row["transition"] == "recovered" for row in hop1_pairs),
            },
            "extraction_type_failure": {
                "n": sum(row["extraction_type_failure"] for row in hop1_pairs),
                "recovered": sum(row["extraction_type_failure"] and row["transition"] == "recovered" for row in hop1_pairs),
            },
        },
        "model": {
            "hop2_delta": spec["hop2_delta"],
            "hop2_recalibration": spec["hop2_recalibration"],
        },
        "held_out_questions_executed": False,
    }
    # P5 recovery effectiveness
    gains = sum(scored[chosen["P5"][qid]][qid]["em"] > scored["R00"][qid]["em"] for qid in ids)
    losses = sum(scored[chosen["P5"][qid]][qid]["em"] < scored["R00"][qid]["em"] for qid in ids)
    interventions = sum(costs(qid, chosen["P5"][qid], 2)["interventions"] for qid in ids)
    metrics["p5_effectiveness"] = {
        "em_gains": gains,
        "em_losses": losses,
        "net": gains - losses,
        "interventions": interventions,
        "gains_per_intervention": None if interventions == 0 else gains / interventions,
        "semantic_gains": sum(
            scored[chosen["P5"][qid]][qid]["semantic"] == "correct" and scored["R00"][qid]["semantic"] != "correct"
            for qid in ids
        ),
        "semantic_losses": sum(
            scored["R00"][qid]["semantic"] == "correct" and scored[chosen["P5"][qid]][qid]["semantic"] != "correct"
            for qid in ids
        ),
    }
    decision_by_id = {row["question_id"]: row for row in decisions}
    sufficient_interventions = 0
    insufficient_intervened = 0
    insufficient_recovered = 0
    for qid in ids:
        row = decision_by_id[qid]
        trajectory = chosen["P5"][qid]
        checks = []
        if int(row["hop1_intervene_p5"]):
            checks.append((scored["R00"][qid]["hop1_evidence"], scored[trajectory][qid]["hop1_evidence"]))
        if int(row["hop2_intervene_p5"] or 0):
            parent = "R10" if int(row["hop1_intervene_p5"]) else "R00"
            checks.append((scored[parent][qid]["hop2_evidence"], scored[trajectory][qid]["hop2_evidence"]))
        for before, after in checks:
            if before == "sufficient":
                sufficient_interventions += 1
            if before == "insufficient":
                insufficient_intervened += 1
                if after == "sufficient":
                    insufficient_recovered += 1
    metrics["p5_effectiveness"]["interventions_on_sufficient_contexts"] = sufficient_interventions
    metrics["p5_effectiveness"]["insufficient_contexts_intervened"] = insufficient_intervened
    metrics["p5_effectiveness"]["insufficient_contexts_recovered"] = insufficient_recovered
    dump_json(OUT / "phase4_metrics.json", metrics)
    _figures(spec, summaries, p2, metrics)
    dump_json(
        OUT / "_complete_preview.json",
        {
            "policy_em": {name: summaries[name]["final_em"] for name in summaries},
            "random_em": p2["final_em"],
            "hop2": metrics["hop2_paired_recovery"],
            "p5": metrics["p5_effectiveness"],
        },
    )


def _figures(spec, summaries, p2, metrics) -> None:
    hop2 = spec["hop2_recalibration"]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8))
    axes[0].bar(
        ["Before adjustment", "After adjustment"],
        [hop2["before"]["mean_probability_definite"], hop2["after"]["mean_probability_definite"]],
        color=["#4C78A8", "#F58518"],
    )
    axes[0].axhline(hop2["prevalence_sufficient"], color="#333333", linestyle="--", label="Observed hop-2 prevalence")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Mean predicted probability")
    axes[0].set_title("Hop 2 mean probability")
    axes[0].legend(frameon=False, loc="upper right")
    axes[1].bar(
        ["Hop 1", "Hop 2 before", "Hop 2 after"],
        [spec["development_hop1"]["brier"], hop2["before"]["brier"], hop2["after"]["brier"]],
        color=["#4C78A8", "#4C78A8", "#F58518"],
    )
    axes[1].set_ylim(0, 0.22)
    axes[1].set_ylabel("Brier score")
    axes[1].set_title("Development Brier score")
    fig.tight_layout()
    fig.savefig(OUT / "phase4_calibration_by_hop.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    points = [
        ("P0", summaries["P0"]["runtime_per_question"], summaries["P0"]["final_em"], (0, 8)),
        ("P1", summaries["P1"]["runtime_per_question"], summaries["P1"]["final_em"], (0, 8)),
        ("P3", summaries["P3"]["runtime_per_question"], summaries["P3"]["final_em"], (10, 8)),
        ("P4", summaries["P4"]["runtime_per_question"], summaries["P4"]["final_em"], (0, 8)),
        ("P5", summaries["P5"]["runtime_per_question"], summaries["P5"]["final_em"], (0, 8)),
    ]
    for name, runtime, em, offset in points:
        ax.scatter(runtime, em, s=46)
        ax.annotate(name, (runtime, em), textcoords="offset points", xytext=offset, ha="center")
    ax.scatter(p2["runtime_per_question"], p2["final_em"], marker="x", s=50, color="#333333")
    ax.annotate("P2", (p2["runtime_per_question"], p2["final_em"]), textcoords="offset points", xytext=(-12, -12), ha="center")
    ax.set_ylim(0.28, 0.38)
    ax.set_xlabel("Reader, rerank, and sufficiency seconds per question")
    ax.set_ylabel("Final exact match")
    ax.set_title("Final-answer accuracy and processing time")
    fig.tight_layout()
    fig.savefig(OUT / "phase4_policy_performance.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    labels = ["Hop 1\nretrieval", "Hop 1\nextraction", "Hop 2\nretrieval", "Hop 2\nextraction"]
    recovered = [
        metrics["hop1_recovery"]["retrieval_failure"]["recovered"],
        metrics["hop1_recovery"]["extraction_type_failure"]["recovered"],
        metrics["hop2_paired_recovery"]["retrieval_failure"]["recovered"],
        metrics["hop2_paired_recovery"]["extraction_type_failure"]["recovered"],
    ]
    total = [
        metrics["hop1_recovery"]["retrieval_failure"]["n"],
        metrics["hop1_recovery"]["extraction_type_failure"]["n"],
        metrics["hop2_paired_recovery"]["retrieval_failure"]["n"],
        metrics["hop2_paired_recovery"]["extraction_type_failure"]["n"],
    ]
    positions = np.arange(len(labels))
    ax.bar(positions, total, color="#D9D9D9", label="Insufficient contexts")
    ax.bar(positions, recovered, color="#4C78A8", label="Recovered to sufficient")
    for position, count, recovered_count in zip(positions, total, recovered):
        ax.text(position, count + 0.3, f"{recovered_count}/{count}", ha="center", va="bottom")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(total) + 3)
    ax.set_ylabel("Contexts")
    ax.set_title("Recovery of insufficient evidence")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "phase4_recovery_by_failure_type.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
