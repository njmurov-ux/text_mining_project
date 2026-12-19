"""Evaluate the frozen Phase 5 policies from cached held-out trajectories.

This script does not refit the uncertainty model, change the threshold, or
rerun retrieval or generation. Random-policy probabilities stay fixed during
the primary bootstrap, so those intervals are conditional on the observed P5
intervention counts.
"""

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
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import dump_json
from src.evaluation import exact_match, token_f1
from src.phase3 import connected_group_ids, grouped_resample_indices
from src.phase3b import binary_sufficiency, bridge_usability
from src.phase4 import calibrated_probability, choose_trajectory, final_output_state
from src.phase5 import mixture_weights, ordinary_logit, policy_decision, random_budget

OUT = REPO_ROOT / "artifacts" / "phase5"
SEED = 20261217
DRAWS = 2000
BOOTSTRAP = 5000
TRAJECTORIES = ("R00", "R10", "R01", "R11")


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_trajectories(path: Path) -> dict[str, dict[str, dict]]:
    rows = {name: {} for name in TRAJECTORIES}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows[row["trajectory"]][row["question_id"]] = row
    return rows


def load_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def context_key(question_id: str, hop: dict) -> str:
    ids = ",".join(item["global_id"] for item in hop["retrieved"])
    return f"{question_id}||{hop['hop']}||{hop['question']}||{ids}"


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
                "low": float(edges[index]),
                "high": float(edges[index + 1]),
                "n": int(mask.sum()),
                "mean_probability": None if not mask.any() else float(probability[mask].mean()),
                "observed": None if not mask.any() else float(labels[mask].mean()),
            }
        )
    return rows


def calibration_block(probability: np.ndarray, labels: np.ndarray, prevalence_ref: float) -> dict:
    insufficient = 1 - labels
    constant = np.full(len(labels), prevalence_ref)
    return {
        "n": int(len(labels)),
        "n_sufficient": int(labels.sum()),
        "n_insufficient": int(insufficient.sum()),
        "prevalence_sufficient": float(labels.mean()) if len(labels) else None,
        "mean_probability": float(probability.mean()) if len(probability) else None,
        "auroc": None if len(np.unique(labels)) < 2 else float(roc_auc_score(labels, probability)),
        "average_precision_insufficient": None
        if len(np.unique(insufficient)) < 2
        else float(average_precision_score(insufficient, 1.0 - probability)),
        "brier": float(brier_score_loss(labels, probability)),
        "log_loss": float(log_loss(labels, np.clip(probability, 1e-6, 1 - 1e-6), labels=[0, 1])),
        "reference_prevalence": prevalence_ref,
        "reference_brier": float(brier_score_loss(labels, constant)),
        "reference_log_loss": float(log_loss(labels, np.clip(constant, 1e-6, 1 - 1e-6), labels=[0, 1])),
        "reliability": reliability(probability, labels),
    }


def brier_difference_interval(raw: np.ndarray, calibrated: np.ndarray, labels: np.ndarray, groups: list[str]) -> dict:
    rng = np.random.default_rng(SEED)
    diffs = []
    raw_brier = (raw - labels) ** 2
    cal_brier = (calibrated - labels) ** 2
    for _ in range(BOOTSTRAP):
        take = grouped_resample_indices(groups, rng)
        diffs.append(float(cal_brier[take].mean() - raw_brier[take].mean()))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {
        "difference": float(cal_brier.mean() - raw_brier.mean()),
        "ci95": [float(lo), float(hi)],
        "draws": BOOTSTRAP,
        "seed": SEED,
        "note": "Negative values mean the calibrated Brier score is lower than the raw score.",
    }


def hop_cost(hop: dict, recovered: bool, charge_sufficiency: bool) -> dict:
    reader = float(hop.get("reader_seconds") or hop["generation"].get("seconds") or 0)
    if recovered and hop.get("same_context_as_ordinary"):
        reader = float(hop.get("reader_seconds") or 0) or reader
    return {
        "dense_calls": 1,
        "bm25_calls": 1 if recovered else 0,
        "rerank_calls": 1 if recovered else 0,
        "sufficiency_calls": 1 if charge_sufficiency else 0,
        "reader_calls": 1,
        "dense_seconds": float(hop.get("dense_seconds") or 0) + float(hop.get("query_encode_seconds") or 0),
        "bm25_seconds": float(hop.get("bm25_seconds") or 0) if recovered else 0.0,
        "rerank_seconds": float(hop.get("rerank_seconds") or 0) if recovered else 0.0,
        "sufficiency_seconds": float(hop.get("sufficiency_seconds") or 0) if charge_sufficiency else 0.0,
        "reader_seconds": reader,
    }


def add_cost(total: dict, item: dict) -> None:
    for key, value in item.items():
        total[key] = total.get(key, 0) + value


def trajectory_cost(record: dict, recovered_hops: set[int], sufficiency_hops: set[int]) -> dict:
    total = {
        "dense_calls": 0,
        "bm25_calls": 0,
        "rerank_calls": 0,
        "sufficiency_calls": 0,
        "reader_calls": 0,
        "dense_seconds": 0.0,
        "bm25_seconds": 0.0,
        "rerank_seconds": 0.0,
        "sufficiency_seconds": 0.0,
        "reader_seconds": 0.0,
        "interventions": 0,
    }
    for hop in record["hops"]:
        recovered = hop["hop"] in recovered_hops
        add_cost(total, hop_cost(hop, recovered, hop["hop"] in sufficiency_hops))
        if recovered:
            total["interventions"] += 1
    total["runtime"] = (
        total["dense_seconds"]
        + total["bm25_seconds"]
        + total["rerank_seconds"]
        + total["sufficiency_seconds"]
        + total["reader_seconds"]
    )
    return total


def policy_cost_plan(policy: str, trajectory: str, reached_hop2: bool, hop1_intervene: bool, hop2_intervene: bool) -> tuple[set[int], set[int]]:
    recovered = set()
    scored = set()
    if policy == "P0":
        return recovered, scored
    if policy == "P1":
        recovered.add(1)
        if trajectory in {"R11", "R01"} or (reached_hop2 and trajectory == "R11"):
            recovered.add(2)
        if trajectory == "R11":
            recovered.add(2)
        if trajectory == "R10":
            recovered = {1}
        return recovered, scored
    if policy == "P3":
        scored.add(1)
        if hop1_intervene:
            recovered.add(1)
        return recovered, scored
    if policy == "P4":
        scored.add(1)
        if reached_hop2:
            scored.add(2)
            if hop2_intervene:
                recovered.add(2)
        return recovered, scored
    if policy == "P5":
        scored.add(1)
        if hop1_intervene:
            recovered.add(1)
        if reached_hop2:
            scored.add(2)
            if hop2_intervene:
                recovered.add(2)
        return recovered, scored
    raise KeyError(policy)


def main() -> None:
    spec = load_json(REPO_ROOT / "artifacts" / "phase4" / "phase4_model_spec.json")
    splits = load_json(REPO_ROOT / "artifacts" / "manifests" / "splits_v1.json")
    ids = list(splits["splits"]["evaluation"]["ids"])
    trajectories = load_trajectories(OUT / "phase5_trajectories.jsonl")
    if any(set(rows) != set(ids) for rows in trajectories.values()):
        raise SystemExit("Held-out trajectories do not cover the 400 predefined ids.")
    groups_map = connected_group_ids(ids)
    groups = [groups_map[qid] for qid in ids]

    evidence_rows = load_csv(OUT / "phase5_evidence_annotations.csv")
    evidence = {}
    for row in evidence_rows:
        evidence[row["context_key"]] = row["evidence"]
    semantic_rows = load_csv(OUT / "phase5_final_answer_annotations.csv")
    semantic = {row["answer_id"]: row for row in semantic_rows}

    questions = {}
    for line in Path(r"D:\text_mining_cache\musique\musique_ans_v1.0_dev.jsonl").open(encoding="utf-8"):
        row = json.loads(line)
        if row["id"] in trajectories["R00"]:
            questions[row["id"]] = row

    def label_for(qid: str, trajectory: str, hop_index: int) -> str:
        record = trajectories[trajectory][qid]
        if hop_index >= len(record["hops"]):
            return ""
        key = context_key(qid, record["hops"][hop_index])
        if key not in evidence:
            raise SystemExit(f"Missing evidence annotation for {key}")
        return evidence[key]

    scored = {name: {} for name in TRAJECTORIES}
    for name in TRAJECTORIES:
        for qid, record in trajectories[name].items():
            refs = [questions[qid]["answer"], *(questions[qid].get("answer_aliases") or [])]
            final = "insufficient evidence" if record.get("terminated") else (record.get("final_prediction") or "")
            generation = record["hops"][-1]["generation"]
            state = (
                bridge_usability(
                    record["hops"][0]["generation"].get("parsed_answer"),
                    bool(record["hops"][0]["generation"].get("parse_ok")),
                    bool(record["hops"][0]["generation"].get("truncated")),
                )
                if record.get("terminated")
                else final_output_state(generation)
            )
            answer_id = f"{qid}::{final}"
            scored[name][qid] = {
                "final_prediction": final,
                "em": int(exact_match(final, refs)),
                "f1": float(token_f1(final, refs)),
                "state": state,
                "semantic": semantic[answer_id]["semantic_label"],
                "valid_final": state == "valid",
            }

    decisions = []
    chosen = {policy: {} for policy in ("P0", "P1", "P3", "P4", "P5")}
    diagnostics = {name: {} for name in ("raw_cutoff", "s1_unadjusted", "s1_adjusted")}
    for qid in ids:
        bundle = {name: trajectories[name][qid] for name in TRAJECTORIES}
        p5 = policy_decision(bundle, spec, "adjusted")
        raw = policy_decision(bundle, spec, "raw")
        plain = policy_decision(bundle, spec, "unadjusted")
        hop1_s1 = calibrated_probability(spec, ordinary_logit(bundle["R00"]["hops"][0]), 1)
        row = {
            "question_id": qid,
            "group_id": groups_map[qid],
            "hop1_raw": float(bundle["R00"]["hops"][0]["evidence_sufficiency"]["score"]),
            "hop1_s1": hop1_s1,
            "hop1_intervene_p5": int(p5["hop1_intervene"]),
            "hop1_intervene_raw": int(raw["hop1_intervene"]),
            "hop1_intervene_unadjusted": int(plain["hop1_intervene"]),
            "p5_parent": p5["parent_trajectory"],
            "p5_trajectory": p5["trajectory"],
        }
        parent = bundle[p5["parent_trajectory"]]
        if len(parent["hops"]) > 1 and not parent.get("terminated"):
            hop2 = parent["hops"][1]
            row.update(
                {
                    "hop2_reached_p5": 1,
                    "hop2_raw": float(hop2["evidence_sufficiency"]["score"]),
                    "hop2_s1": calibrated_probability(spec, ordinary_logit(hop2), 2, 0.0),
                    "hop2_s1_adjusted": calibrated_probability(spec, ordinary_logit(hop2), 2, float(spec["hop2_delta"])),
                    "hop2_intervene_p5": int(p5["hop2_intervene"]),
                }
            )
        else:
            row.update(
                {
                    "hop2_reached_p5": 0,
                    "hop2_raw": "",
                    "hop2_s1": "",
                    "hop2_s1_adjusted": "",
                    "hop2_intervene_p5": 0,
                }
            )
        decisions.append(row)
        chosen["P0"][qid] = "R00"
        chosen["P1"][qid] = "R11" if len(bundle["R10"]["hops"]) > 1 else "R10"
        chosen["P3"][qid] = choose_trajectory(p5["hop1_intervene"], False, bundle)
        p4 = policy_decision(
            {
                "R00": bundle["R00"],
                "R10": bundle["R00"],
                "R01": bundle["R01"],
                "R11": bundle["R01"],
            },
            spec,
            "adjusted",
        )
        # P4 never recovers hop 1. Recompute hop-2 on the ordinary parent only.
        hop2_p4 = False
        if len(bundle["R00"]["hops"]) > 1 and not bundle["R00"].get("terminated"):
            hop2_p4 = calibrated_probability(spec, ordinary_logit(bundle["R00"]["hops"][1]), 2, float(spec["hop2_delta"])) < 0.5
        chosen["P4"][qid] = choose_trajectory(False, hop2_p4, bundle)
        chosen["P5"][qid] = p5["trajectory"]
        diagnostics["raw_cutoff"][qid] = raw["trajectory"]
        diagnostics["s1_unadjusted"][qid] = plain["trajectory"]
        diagnostics["s1_adjusted"][qid] = p5["trajectory"]
        row["hop2_intervene_p4"] = int(hop2_p4)
        row["p4_trajectory"] = chosen["P4"][qid]
        row["p3_trajectory"] = chosen["P3"][qid]
        row["p1_trajectory"] = chosen["P1"][qid]

    decision_by_id = {row["question_id"]: row for row in decisions}

    def summarize(mapping: dict[str, str], policy: str | None, diagnostic: bool = False) -> dict:
        em = np.array([scored[mapping[qid]][qid]["em"] for qid in ids], dtype=float)
        f1 = np.array([scored[mapping[qid]][qid]["f1"] for qid in ids], dtype=float)
        semantic_ok = np.array([scored[mapping[qid]][qid]["semantic"] == "correct" for qid in ids], dtype=float)
        abstain = np.array([scored[mapping[qid]][qid]["state"] == "abstention" for qid in ids], dtype=float)
        valid = np.array([scored[mapping[qid]][qid]["valid_final"] for qid in ids], dtype=bool)
        costs = []
        for qid in ids:
            name = mapping[qid]
            record = trajectories[name][qid]
            reached = len(record["hops"]) > 1
            if diagnostic:
                recovered, sufficiency = policy_cost_plan("P5", name, reached, name in {"R10", "R11"}, name in {"R01", "R11"})
            elif policy == "P1":
                recovered, sufficiency = ({1, 2} if reached else {1}), set()
            elif policy == "P0":
                recovered, sufficiency = set(), set()
            elif policy == "P3":
                hop1 = bool(decision_by_id[qid]["hop1_intervene_p5"])
                recovered, sufficiency = policy_cost_plan("P3", name, reached, hop1, False)
            elif policy == "P4":
                hop2 = bool(decision_by_id[qid]["hop2_intervene_p4"])
                recovered, sufficiency = policy_cost_plan("P4", name, reached, False, hop2)
            else:
                hop1 = bool(decision_by_id[qid]["hop1_intervene_p5"])
                hop2 = bool(decision_by_id[qid]["hop2_intervene_p5"])
                recovered, sufficiency = policy_cost_plan("P5", name, reached, hop1, hop2)
            costs.append(trajectory_cost(record, recovered, sufficiency))
        valid_em = em[valid]
        return {
            "final_em": float(em.mean()),
            "final_f1": float(f1.mean()),
            "semantic_accuracy": float(semantic_ok.mean()),
            "abstention_rate": float(abstain.mean()),
            "valid_final_rate": float(valid.mean()),
            "em_valid_final_only": None if not valid.any() else float(valid_em.mean()),
            "n_valid_final": int(valid.sum()),
            "interventions_per_question": float(np.mean([row["interventions"] for row in costs])),
            "runtime_per_question": float(np.mean([row["runtime"] for row in costs])),
            "dense_calls": int(sum(row["dense_calls"] for row in costs)),
            "bm25_calls": int(sum(row["bm25_calls"] for row in costs)),
            "rerank_calls": int(sum(row["rerank_calls"] for row in costs)),
            "sufficiency_calls": int(sum(row["sufficiency_calls"] for row in costs)),
            "reader_calls": int(sum(row["reader_calls"] for row in costs)),
            "dense_seconds_per_question": float(np.mean([row["dense_seconds"] for row in costs])),
            "bm25_seconds_per_question": float(np.mean([row["bm25_seconds"] for row in costs])),
            "rerank_seconds_per_question": float(np.mean([row["rerank_seconds"] for row in costs])),
            "sufficiency_seconds_per_question": float(np.mean([row["sufficiency_seconds"] for row in costs])),
            "reader_seconds_per_question": float(np.mean([row["reader_seconds"] for row in costs])),
            "semantic_counts": dict(Counter(scored[mapping[qid]][qid]["semantic"] for qid in ids)),
            "em_vector": em,
            "f1_vector": f1,
            "semantic_vector": semantic_ok,
        }

    summaries = {policy: summarize(chosen[policy], policy) for policy in ("P0", "P1", "P3", "P4", "P5")}
    diagnostic_summaries = {name: summarize(mapping, "P5", diagnostic=True) for name, mapping in diagnostics.items()}

    n = len(ids)
    i1 = sum(decision_by_id[qid]["hop1_intervene_p5"] for qid in ids)
    i2 = sum(decision_by_id[qid]["hop2_intervene_p5"] for qid in ids)
    r0 = sum(len(trajectories["R00"][qid]["hops"]) > 1 for qid in ids)
    r1 = sum(len(trajectories["R10"][qid]["hops"]) > 1 for qid in ids)
    budget = random_budget(n, i1, i2, r0, r1)
    q1, q2 = budget["q1"], budget["q2"]

    random_rows = []
    for qid in ids:
        reach0 = len(trajectories["R00"][qid]["hops"]) > 1
        reach1 = len(trajectories["R10"][qid]["hops"]) > 1
        weights = mixture_weights(q1, q2, reach0, reach1)
        random_rows.append(
            {
                "question_id": qid,
                "em": sum(weights[name] * scored[name][qid]["em"] for name in weights),
                "f1": sum(weights[name] * scored[name][qid]["f1"] for name in weights),
                "semantic": sum(weights[name] * (scored[name][qid]["semantic"] == "correct") for name in weights),
                "abstention": sum(weights[name] * (scored[name][qid]["state"] == "abstention") for name in weights),
                "interventions": q1 + (((1 - q1) * reach0 + q1 * reach1) * q2),
                "weights": weights,
            }
        )
    rng = np.random.default_rng(SEED)
    draw_em, draw_f1, draw_sem, draw_int = [], [], [], []
    for _ in range(DRAWS):
        em_draw, f1_draw, sem_draw, int_draw = [], [], [], []
        for qid in ids:
            hop1 = bool(rng.random() < q1)
            parent = "R10" if hop1 else "R00"
            reached = len(trajectories[parent][qid]["hops"]) > 1
            hop2 = bool(reached and rng.random() < q2)
            name = choose_trajectory(hop1, hop2, {key: trajectories[key][qid] for key in TRAJECTORIES})
            em_draw.append(scored[name][qid]["em"])
            f1_draw.append(scored[name][qid]["f1"])
            sem_draw.append(scored[name][qid]["semantic"] == "correct")
            int_draw.append(int(hop1) + int(hop2))
        draw_em.append(float(np.mean(em_draw)))
        draw_f1.append(float(np.mean(f1_draw)))
        draw_sem.append(float(np.mean(sem_draw)))
        draw_int.append(float(np.mean(int_draw)))

    random_runtime = []
    random_cost_parts = []
    for qid, row in zip(ids, random_rows):
        parts = []
        for name, weight in row["weights"].items():
            record = trajectories[name][qid]
            reached = len(record["hops"]) > 1
            recovered = set()
            if name in {"R10", "R11"}:
                recovered.add(1)
            if name in {"R01", "R11"} and reached:
                recovered.add(2)
            cost = trajectory_cost(record, recovered, set())
            parts.append((weight, cost))
        random_runtime.append(sum(weight * cost["runtime"] for weight, cost in parts))
        random_cost_parts.append(parts)

    p2 = {
        "final_em": float(np.mean([row["em"] for row in random_rows])),
        "final_f1": float(np.mean([row["f1"] for row in random_rows])),
        "semantic_accuracy": float(np.mean([row["semantic"] for row in random_rows])),
        "abstention_rate": float(np.mean([row["abstention"] for row in random_rows])),
        "interventions_per_question": float(np.mean([row["interventions"] for row in random_rows])),
        "runtime_per_question": float(np.mean(random_runtime)),
        "budget": budget,
        "observed_p5_hop1_interventions": i1,
        "observed_p5_hop2_interventions": i2,
        "reach_ordinary_hop1": r0,
        "reach_recovered_hop1": r1,
        "expected_hop2_interventions": float(budget["expected_reach"] * q2),
        "capping_mismatch": bool(budget["q2_capped"]),
        "draw_em_mean": float(np.mean(draw_em)),
        "draw_em_ci95": [float(x) for x in np.quantile(draw_em, [0.025, 0.975])],
        "draw_f1_mean": float(np.mean(draw_f1)),
        "draw_semantic_mean": float(np.mean(draw_sem)),
        "draw_interventions_mean": float(np.mean(draw_int)),
        "draws": DRAWS,
        "seed": SEED,
        "uses_answers_or_labels_for_decisions": False,
        "computation_matched": False,
    }

    comparisons = {}
    p5_em = summaries["P5"]["em_vector"]
    p5_f1 = summaries["P5"]["f1_vector"]
    for other in ("P0", "P1"):
        comparisons[f"P5_minus_{other}_em"] = paired_interval(summaries[other]["em_vector"], p5_em, groups)
        comparisons[f"P5_minus_{other}_f1"] = paired_interval(summaries[other]["f1_vector"], p5_f1, groups)
        comparisons[f"P5_minus_{other}_semantic"] = paired_interval(
            summaries[other]["semantic_vector"], summaries["P5"]["semantic_vector"], groups
        )
        comparisons[f"P5_minus_{other}_em_counts"] = {
            "gains": int(np.sum(p5_em > summaries[other]["em_vector"])),
            "losses": int(np.sum(p5_em < summaries[other]["em_vector"])),
            "unchanged": int(np.sum(p5_em == summaries[other]["em_vector"])),
        }
    random_em = np.array([row["em"] for row in random_rows])
    random_f1 = np.array([row["f1"] for row in random_rows])
    random_sem = np.array([row["semantic"] for row in random_rows])
    comparisons["P5_minus_P2_em"] = paired_interval(random_em, p5_em, groups)
    comparisons["P5_minus_P2_f1"] = paired_interval(random_f1, p5_f1, groups)
    comparisons["P5_minus_P2_semantic"] = paired_interval(random_sem, summaries["P5"]["semantic_vector"], groups)
    for key in ("P5_minus_P2_em", "P5_minus_P2_f1", "P5_minus_P2_semantic"):
        comparisons[key]["conditional_on_fixed_random_probabilities"] = True
    comparisons["bootstrap_note"] = (
        "P2 intervals use the exact per-question expected outcome. The random-policy probabilities "
        "were held fixed, so the intervals are conditional on those probabilities."
    )

    hop1_prev = float(spec["development_hop1"]["prevalence_sufficient"])
    hop2_prev = float(spec["hop2_recalibration"]["prevalence_sufficient"])
    calibration = {"hop1": {}, "hop2_r00": {}, "excluded_ambiguous": {}}

    def collect(hop: int, trajectory: str, reached_only: bool) -> tuple[list[float], list[float], list[float], list[int], list[str], int, int]:
        raw, s1, adjusted, labels, group_ids = [], [], [], [], []
        ambiguous = 0
        attempted = 0
        for qid in ids:
            record = trajectories[trajectory][qid]
            if reached_only and (len(record["hops"]) < hop or record.get("terminated") and hop == 2):
                if hop == 2 and len(record["hops"]) < 2:
                    continue
            if len(record["hops"]) < hop:
                continue
            attempted += 1
            label = label_for(qid, trajectory, hop - 1)
            binary = binary_sufficiency(label)
            if binary is None:
                ambiguous += 1
                continue
            hop_row = record["hops"][hop - 1]
            raw.append(float(hop_row["evidence_sufficiency"]["score"]))
            logit = ordinary_logit(hop_row)
            s1.append(calibrated_probability(spec, logit, 1 if hop == 1 else 2, 0.0))
            adjusted.append(calibrated_probability(spec, logit, hop, float(spec["hop2_delta"]) if hop == 2 else 0.0))
            labels.append(binary)
            group_ids.append(groups_map[qid])
        return raw, s1, adjusted, labels, group_ids, ambiguous, attempted

    raw1, s1_1, adj1, y1, g1, amb1, att1 = collect(1, "R00", False)
    raw2, s1_2, adj2, y2, g2, amb2, att2 = collect(2, "R00", True)
    y1 = np.asarray(y1, dtype=float)
    y2 = np.asarray(y2, dtype=float)
    calibration["hop1"] = {
        "population": "All 400 held-out R00 hop-1 contexts.",
        "attempted": att1,
        "excluded_ambiguous": amb1,
        "raw": calibration_block(np.asarray(raw1), y1, hop1_prev),
        "s1": calibration_block(np.asarray(s1_1), y1, hop1_prev),
        "s1_brier_minus_raw": brier_difference_interval(np.asarray(raw1), np.asarray(s1_1), y1, g1),
    }
    calibration["hop2_r00"] = {
        "population": "R00 hop-2 contexts that reached hop 2. Results are conditional on reaching hop 2.",
        "attempted": att2,
        "excluded_ambiguous": amb2,
        "raw": calibration_block(np.asarray(raw2), y2, hop2_prev),
        "s1_unadjusted": calibration_block(np.asarray(s1_2), y2, hop2_prev),
        "s1_adjusted": calibration_block(np.asarray(adj2), y2, hop2_prev),
        "adjusted_brier_minus_raw": brier_difference_interval(np.asarray(raw2), np.asarray(adj2), y2, g2),
        "adjusted_brier_minus_unadjusted": brier_difference_interval(np.asarray(s1_2), np.asarray(adj2), y2, g2),
        "monotonic_note": "The hop-2 intercept adjustment is monotonic, so it does not change AUROC relative to unadjusted S1.",
    }

    failure_rows = []
    for qid in ids:
        decision = decision_by_id[qid]
        checks = []
        if decision["hop1_intervene_p5"]:
            checks.append((1, "R00", "R10"))
        if decision["hop2_intervene_p5"]:
            parent = decision["p5_parent"]
            recovered = decision["p5_trajectory"]
            checks.append((2, parent, recovered))
        for hop, ordinary, recovered in checks:
            base = trajectories[ordinary][qid]
            rec = trajectories[recovered][qid]
            if hop == 2 and (len(base["hops"]) < 2 or len(rec["hops"]) < 2):
                continue
            before = label_for(qid, ordinary, hop - 1)
            after = label_for(qid, recovered, hop - 1)
            if before == "insufficient" and after == "sufficient":
                transition = "insufficient_to_sufficient"
            elif before == "insufficient" and after == "insufficient":
                transition = "insufficient_to_insufficient"
            elif before == "sufficient" and after == "insufficient":
                transition = "sufficient_to_insufficient"
            elif before == "sufficient" and after == "sufficient":
                transition = "sufficient_to_sufficient"
            else:
                transition = "ambiguous"
            support = base["evaluation"]["hops"][hop - 1]["support_recall_at_3"]
            failure_rows.append(
                {
                    "question_id": qid,
                    "hop": hop,
                    "ordinary_trajectory": ordinary,
                    "recovered_trajectory": recovered,
                    "evidence_before": before,
                    "evidence_after": after,
                    "transition": transition,
                    "support_recall_before": support,
                    "retrieval_failure": int(before == "insufficient" and float(support or 0) == 0),
                    "extraction_type_failure": int(before == "insufficient" and float(support or 0) == 1),
                    "final_em_before": scored[ordinary][qid]["em"],
                    "final_em_after": scored[recovered][qid]["em"],
                    "p5_intervened": 1,
                    "annotation_status": "provisional",
                }
            )

    write_outputs(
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
        calibration,
        failure_rows,
        random_rows,
        questions,
        semantic,
        spec,
    )
    print("P0", summaries["P0"]["final_em"], "P5", summaries["P5"]["final_em"], "P2", p2["final_em"])


def write_outputs(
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
    calibration,
    failure_rows,
    random_rows,
    questions,
    semantic,
    spec,
) -> None:
    with (OUT / "phase5_policy_decisions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(decisions[0]))
        writer.writeheader()
        writer.writerows(decisions)

    random_by_id = {row["question_id"]: row for row in random_rows}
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
            row[f"{policy}_state"] = item["state"]
        row["P2_em_expected"] = random_by_id[qid]["em"]
        row["P2_f1_expected"] = random_by_id[qid]["f1"]
        row["P2_semantic_expected"] = random_by_id[qid]["semantic"]
        question_rows.append(row)
    with (OUT / "phase5_question_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(question_rows[0]))
        writer.writeheader()
        writer.writerows(question_rows)

    with (OUT / "phase5_failure_analysis.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(failure_rows[0]))
        writer.writeheader()
        writer.writerows(failure_rows)

    def clean(summary: dict) -> dict:
        return {key: value for key, value in summary.items() if not key.endswith("_vector")}

    metrics = {
        "label_status": "provisional",
        "held_out_questions": 400,
        "policies": {name: clean(summary) for name, summary in summaries.items()},
        "random_policy": p2,
        "calibration_diagnostic": {name: clean(summary) for name, summary in diagnostic_summaries.items()},
        "paired_comparisons": comparisons,
        "calibration": calibration,
        "failure_analysis": {
            "n": len(failure_rows),
            "transitions": dict(Counter(row["transition"] for row in failure_rows)),
            "by_hop": {},
        },
        "development_comparison": {
            "phase4_p0_em": 0.30,
            "phase4_p5_em": 0.35,
            "phase4_p1_em": 0.33,
            "phase4_p2_em": 0.3097,
            "note": "Development figures are the Phase 4 exact-match results. Semantic development figures after human validation were P0 0.35 and P5 0.39.",
        },
        "model": {
            "hop2_delta": spec["hop2_delta"],
            "threshold": spec["threshold"],
            "coefficients": spec["coefficients"],
            "intercept": spec["intercept"],
        },
        "held_out_optimization": False,
    }
    for hop in (1, 2):
        rows = [row for row in failure_rows if row["hop"] == hop]
        metrics["failure_analysis"]["by_hop"][str(hop)] = {
            "transitions": dict(Counter(row["transition"] for row in rows)),
            "retrieval_failure": {
                "n": sum(row["retrieval_failure"] for row in rows),
                "recovered": sum(row["retrieval_failure"] and row["transition"] == "insufficient_to_sufficient" for row in rows),
            },
            "extraction_type_failure": {
                "n": sum(row["extraction_type_failure"] for row in rows),
                "recovered": sum(row["extraction_type_failure"] and row["transition"] == "insufficient_to_sufficient" for row in rows),
            },
            "successful_recovery_and_correct_final": sum(
                row["transition"] == "insufficient_to_sufficient" and row["final_em_after"] == 1 for row in rows
            ),
        }
    dump_json(OUT / "phase5_metrics.json", metrics)
    figures(summaries, p2, calibration, metrics)


def figures(summaries, p2, calibration, metrics) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
    for axis, hop, series in (
        (axes[0], "hop1", [("raw", "Raw"), ("s1", "S1")]),
        (axes[1], "hop2_r00", [("raw", "Raw"), ("s1_unadjusted", "S1"), ("s1_adjusted", "S1 + hop-2 intercept")]),
    ):
        axis.plot([0, 1], [0, 1], color="#999999", linestyle="--", linewidth=1)
        for key, label in series:
            rows = [row for row in calibration[hop][key]["reliability"] if row["n"]]
            axis.plot(
                [row["mean_probability"] for row in rows],
                [row["observed"] for row in rows],
                marker="o",
                label=label,
            )
            for row in rows:
                axis.annotate(str(row["n"]), (row["mean_probability"], row["observed"]), textcoords="offset points", xytext=(4, 4), fontsize=7)
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_xlabel("Mean predicted probability")
        axis.set_ylabel("Observed sufficient prevalence")
        axis.set_title("Hop 1" if hop == "hop1" else "Hop 2, R00 contexts")
        axis.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "phase5_calibration_by_hop.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    names = ["P0", "P2", "P1", "P3", "P4", "P5"]
    values = [summaries[name]["final_em"] if name != "P2" else p2["final_em"] for name in names]
    ax.bar(names, values, color="#4C78A8")
    for name, value in zip(names, values):
        ax.text(name, value + 0.004, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0.20, 0.38)
    ax.set_ylabel("Final exact match")
    ax.set_title("Held-out exact match")
    fig.tight_layout()
    fig.savefig(OUT / "phase5_policy_comparison.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    labels = ["Hop 1\nretrieval", "Hop 1\nextraction", "Hop 2\nretrieval", "Hop 2\nextraction"]
    recovered = [
        metrics["failure_analysis"]["by_hop"]["1"]["retrieval_failure"]["recovered"],
        metrics["failure_analysis"]["by_hop"]["1"]["extraction_type_failure"]["recovered"],
        metrics["failure_analysis"]["by_hop"]["2"]["retrieval_failure"]["recovered"],
        metrics["failure_analysis"]["by_hop"]["2"]["extraction_type_failure"]["recovered"],
    ]
    total = [
        metrics["failure_analysis"]["by_hop"]["1"]["retrieval_failure"]["n"],
        metrics["failure_analysis"]["by_hop"]["1"]["extraction_type_failure"]["n"],
        metrics["failure_analysis"]["by_hop"]["2"]["retrieval_failure"]["n"],
        metrics["failure_analysis"]["by_hop"]["2"]["extraction_type_failure"]["n"],
    ]
    positions = np.arange(len(labels))
    ax.bar(positions, total, color="#D9D9D9", label="Initially insufficient")
    ax.bar(positions, recovered, color="#4C78A8", label="Recovered to sufficient")
    ymax = max(total) if total else 1
    ax.set_ylim(0, ymax + 8)
    for position, count, recovered_count in zip(positions, total, recovered):
        ax.text(position, count + 1, f"{recovered_count}/{count}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Contexts")
    ax.set_title("Recovery by failure category")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "phase5_recovery_by_failure_type.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
