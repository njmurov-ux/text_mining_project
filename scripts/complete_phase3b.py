"""Assemble Phase 3b hop-2 and recovery results from the labeled trajectories."""

from __future__ import annotations

import csv
import json
import platform
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import dump_json
from src.phase3 import connected_group_ids, grouped_resample_indices
from src.phase3b import score_probabilities

OUT = REPO_ROOT / "artifacts" / "phase3b"
PACKETS = OUT / "_new_packets"


def load_jsonl(path: Path) -> dict[str, dict]:
    return {json.loads(line)["question_id"]: json.loads(line) for line in path.open(encoding="utf-8") if line.strip()}


def load_labels(names: list[str]) -> dict[str, dict]:
    found = {}
    for name in names:
        for row in json.loads((PACKETS / name).read_text(encoding="utf-8")):
            found[row["question_id"]] = row
    return found


def sigmoid(value: float) -> float:
    return float(1 / (1 + np.exp(-value)))


def apply_model(spec: dict, values: list[float]) -> float:
    scaled = [(value - mean) / scale for value, mean, scale in zip(values, spec["scaler_mean"], spec["scaler_scale"])]
    return sigmoid(spec["intercept"] + sum(coef * value for coef, value in zip(spec["coefficients"], scaled)))


def auc(y, p) -> float | None:
    y = np.asarray(y)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, p))


def bootstrap_mean(values: np.ndarray, groups: list[str], draws: int = 5000) -> dict:
    rng = np.random.default_rng(20261217)
    samples = []
    excluded = 0
    for _ in range(draws):
        take = grouped_resample_indices(groups, rng)
        samples.append(float(values[take].mean()))
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return {"mean": float(values.mean()), "ci95": [float(lo), float(hi)], "draws": draws, "one_class_excluded": excluded}


def main() -> None:
    base = load_jsonl(OUT / "phase3b_baseline_predictions.jsonl")
    recovery = load_jsonl(OUT / "phase3b_recovery_predictions.jsonl")
    hop1 = {
        row["question_id"]: row
        for row in csv.DictReader((OUT / "phase3b_annotations.csv").open(encoding="utf-8"))
        if row["dataset"] == "development" and row["hop"] == "1"
    }
    hop2_labels = load_labels(["hop2_0_labels.json", "hop2_1_labels.json"])
    recovery_labels = load_labels(["recovery_0_labels.json", "recovery_1_labels.json"])
    for qid, row in recovery.items():
        if row["hops"][0].get("same_context_as_baseline"):
            recovery_labels[qid] = {"question_id": qid, "label": hop1[qid]["revised_evidence"], "justification": "Same passages as the baseline.", "copied": True}
    spec = json.loads((OUT / "phase3b_model_spec.json").read_text(encoding="utf-8"))["development_fit"]
    summary = json.loads((OUT / "_local_summary.json").read_text(encoding="utf-8"))["revised_metrics"]
    ids = list(base)
    groups = connected_group_ids(ids)

    def s1_of(row, hop_index: int) -> float:
        return apply_model(spec["S1"], [row["hops"][hop_index]["features_preview"]["sufficiency_logit"]])

    rows = []
    for qid in ids:
        left = base[qid]
        right = recovery[qid]
        label0 = hop1[qid]["revised_evidence"]
        label1 = recovery_labels[qid]["label"]
        support0 = int(left["evaluation"]["hop1_support_recall_at_3"])
        support1 = int(right["evaluation"]["hop1_support_recall_at_3"])
        state0 = left["evaluation"]["hop1_bridge_state"]
        definite = label0 in {"sufficient", "insufficient"} and label1 in {"sufficient", "insufficient"}
        if label0 == "insufficient" and label1 == "sufficient":
            transition = "recovered"
        elif label0 == "insufficient" and label1 == "insufficient":
            transition = "unsuccessful"
        elif label0 == "sufficient" and label1 == "sufficient":
            transition = "retained"
        elif label0 == "sufficient" and label1 == "insufficient":
            transition = "regressed"
        else:
            transition = "ambiguous_context"
        hop2 = left["hops"][1] if len(left["hops"]) > 1 else None
        rows.append(
            {
                "question_id": qid,
                "group_id": groups[qid],
                "evidence_r0": label0,
                "evidence_r1": label1,
                "transition": transition,
                "support_r0": support0,
                "support_r1": support1,
                "retrieval_failure": int(support0 == 0 and label0 == "insufficient"),
                "extraction_type_failure": int(support0 == 1 and label0 == "insufficient"),
                "reader_abstention": int(label0 == "sufficient" and state0 != "valid"),
                "reader_exact_miss": int(label0 == "sufficient" and state0 == "valid" and left["evaluation"]["hop1_exact_match"] == 0),
                "bridge_disambiguation": int(label0 == "ambiguous" or hop1[qid]["question_quality"] in {"ambiguous", "underspecified"}),
                "output_format_failure": int(state0 == "malformed"),
                "question_or_reference_issue": int(hop1[qid]["question_quality"] != "well_specified" or hop1[qid]["reference_answer_quality"] != "valid"),
                "bridge_r0": state0,
                "bridge_r1": right["evaluation"]["hop1_bridge_state"],
                "hop1_em_r0": left["evaluation"]["hop1_exact_match"],
                "hop1_em_r1": right["evaluation"]["hop1_exact_match"],
                "final_em_r0": left["evaluation"]["final_exact_match"],
                "final_em_r1": right["evaluation"]["final_exact_match"],
                "final_f1_r0": left["evaluation"]["final_token_f1"],
                "final_f1_r1": right["evaluation"]["final_token_f1"],
                "s1": s1_of(left, 0),
                "hop2_attempted": int(hop2 is not None),
                "hop2_evidence": "" if hop2 is None else hop2_labels[qid]["label"],
                "hop2_support": "" if hop2 is None else left["evaluation"]["hop2_support_recall_at_3"],
                "hop2_raw": "" if hop2 is None else hop2["evidence_sufficiency"]["score"],
                "hop2_s1": "" if hop2 is None else s1_of(left, 1),
                "same_context": int(bool(right["hops"][0].get("same_context_as_baseline"))),
            }
        )

    order = sorted(rows, key=lambda row: row["s1"])
    for index, row in enumerate(order):
        row["lowest_20"] = int(index < 20)

    transitions = Counter(row["transition"] for row in rows)
    by_type = {}
    for kind, flag in (("retrieval_failure", "retrieval_failure"), ("extraction_type_failure", "extraction_type_failure")):
        chosen = [row for row in rows if row[flag]]
        by_type[kind] = {
            "n": len(chosen),
            "recovered": sum(row["transition"] == "recovered" for row in chosen),
            "unsuccessful": sum(row["transition"] == "unsuccessful" for row in chosen),
            "ambiguous_after": sum(row["transition"] == "ambiguous_context" for row in chosen),
        }

    hop2_rows = [row for row in rows if row["hop2_attempted"]]
    hop2_definite = [row for row in hop2_rows if row["hop2_evidence"] in {"sufficient", "insufficient"}]
    y2 = np.array([1 if row["hop2_evidence"] == "sufficient" else 0 for row in hop2_definite])
    raw2 = np.array([float(row["hop2_raw"]) for row in hop2_definite])
    s1_2 = np.array([float(row["hop2_s1"]) for row in hop2_definite])
    prevalence = spec["S1"]["train_prevalence"]
    hop1_dev = [row for row in rows if row["evidence_r0"] in {"sufficient", "insufficient"}]
    y1 = np.array([1 if row["evidence_r0"] == "sufficient" else 0 for row in hop1_dev])
    raw1 = np.array([base[row["question_id"]]["hops"][0]["evidence_sufficiency"]["score"] for row in hop1_dev])
    s1_1 = np.array([row["s1"] for row in hop1_dev])
    hop2_metrics = {
        "n_attempted": len(hop2_rows),
        "n_definite": len(hop2_definite),
        "n_sufficient": int(y2.sum()) if len(y2) else 0,
        "n_insufficient": int(len(y2) - y2.sum()) if len(y2) else 0,
        "n_ambiguous": sum(row["hop2_evidence"] == "ambiguous" for row in hop2_rows),
        "prevalence_sufficient": float(y2.mean()) if len(y2) else None,
        "support_recall": float(np.mean([float(row["hop2_support"]) for row in hop2_rows])),
        "raw_auroc": auc(y2, raw2),
        "s1_auroc": auc(y2, s1_2),
        "raw_brier": float(brier_score_loss(y2, np.clip(raw2, 1e-6, 1 - 1e-6))) if len(y2) else None,
        "s1_brier": float(brier_score_loss(y2, np.clip(s1_2, 1e-6, 1 - 1e-6))) if len(y2) else None,
        "s0_brier": float(brier_score_loss(y2, np.full(len(y2), prevalence))) if len(y2) else None,
        "mean_raw_hop1": float(raw1.mean()),
        "mean_raw_hop2": float(np.mean([float(row["hop2_raw"]) for row in hop2_rows])),
        "mean_s1_hop1": float(s1_1.mean()),
        "mean_s1_hop2": float(np.mean([float(row["hop2_s1"]) for row in hop2_rows])),
    }
    hop1_metrics = {
        "n_definite": len(hop1_dev),
        "prevalence_sufficient": float(y1.mean()),
        "support_recall": float(np.mean([row["support_r0"] for row in rows])),
        "raw_auroc": auc(y1, raw1),
        "s1_auroc": auc(y1, s1_1),
        "raw_brier": float(brier_score_loss(y1, np.clip(raw1, 1e-6, 1 - 1e-6))),
        "s1_brier": float(brier_score_loss(y1, np.clip(s1_1, 1e-6, 1 - 1e-6))),
    }

    final_change = np.array([row["final_em_r1"] - row["final_em_r0"] for row in rows])
    group_labels = [row["group_id"] for row in rows]
    low = [row for row in rows if row["lowest_20"]]
    low_change = np.array([row["final_em_r1"] - row["final_em_r0"] for row in low])
    rng = np.random.default_rng(20261217)
    random_means = []
    for _ in range(5000):
        take = rng.choice(len(rows), size=20, replace=False)
        random_means.append(float(final_change[take].mean()))
    selective = {
        "n": 20,
        "final_em_change": float(low_change.mean()),
        "final_em_gains": int((low_change > 0).sum()),
        "final_em_losses": int((low_change < 0).sum()),
        "evidence_recovered": sum(row["transition"] == "recovered" for row in low),
        "evidence_unsuccessful": sum(row["transition"] == "unsuccessful" for row in low),
        "baseline_insufficient": sum(row["evidence_r0"] == "insufficient" for row in low),
        "all_final_em_change": float(final_change.mean()),
        "random_20_mean_of_means": float(np.mean(random_means)),
        "random_20_ci95": [float(x) for x in np.quantile(random_means, [0.025, 0.975])],
        "all_questions_bootstrap": bootstrap_mean(final_change, group_labels),
    }

    _write_tables(rows, hop1, hop2_labels, recovery_labels, base, spec)
    _figures(summary, rows)
    examples = _examples(rows, base, recovery, hop1, hop2_labels, recovery_labels)
    metrics = {
        "label_status": "provisional_coding_agent",
        "researcher_review_pending": True,
        "preferred_model": "S1",
        "calibration_and_development": {
            "calibration": summary["calibration"],
            "development": summary["development"],
            "brier_differences_vs_s0": summary["calibration_brier_difference_vs_s0"],
            "sensitivity": summary["sensitivity_excluding_development_links"],
        },
        "hop_comparison": {"hop1": hop1_metrics, "hop2": hop2_metrics},
        "recovery_transitions": dict(transitions),
        "recoverability_by_failure_type": by_type,
        "selective_recovery": selective,
        "counts": {
            "reader_abstention_despite_sufficient": sum(row["reader_abstention"] for row in rows),
            "reader_exact_miss_despite_sufficient": sum(row["reader_exact_miss"] for row in rows),
            "output_format_failure": sum(row["output_format_failure"] for row in rows),
        },
        "examples": examples,
    }
    dump_json(OUT / "phase3b_metrics.json", metrics)
    print("transitions", dict(transitions))
    print("by type", by_type)
    print("hop2", {key: hop2_metrics[key] for key in ("n_definite", "n_insufficient", "prevalence_sufficient", "support_recall", "raw_auroc", "s1_auroc", "s1_brier", "s0_brier")})
    print("selective", selective)


def _write_tables(rows, hop1, hop2_labels, recovery_labels, base, spec) -> None:
    fields = list(rows[0])
    with (OUT / "phase3b_failure_analysis.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    existing = list(csv.DictReader((OUT / "phase3b_annotations.csv").open(encoding="utf-8")))
    existing = [row for row in existing if not (row["dataset"] == "development" and row["hop"] != "1")]
    extra_fields = list(existing[0])
    for qid, label in hop2_labels.items():
        existing.append(_annotation("development", qid, 2, label, "phase3b_blind_coding_agent"))
    for qid, label in recovery_labels.items():
        provenance = "phase3b_same_context_as_baseline" if label.get("copied") else "phase3b_blind_coding_agent"
        existing.append(_annotation("development_recovery", qid, 1, label, provenance))
    with (OUT / "phase3b_annotations.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=extra_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(existing)
    feature_fields = ["dataset", "question_id", "hop", "group_id", "sufficiency_logit", "dense_max_score", "dense_score_margin", "retriever_agreement", "question_token_recall", "raw_sufficiency_score", "evidence_label"]
    features = []
    prior = {
        (row["dataset"], row["question_id"]): row
        for row in csv.DictReader((OUT / "phase3b_features.csv").open(encoding="utf-8"))
        if row["hop"] in {"1", ""}
    }
    # The file written earlier has no hop column filled for every row. Rebuild hop 1 from the classifier join's source predictions.
    phase3 = {}
    for line in (REPO_ROOT / "artifacts" / "phase3" / "phase3_predictions.jsonl").open(encoding="utf-8"):
        item = json.loads(line)
        if item.get("stage") in {"calibration", "development"} and item.get("prompt_version") == "reader_v2_best_effort":
            phase3[(item["stage"], item["question_id"])] = item
    labels = {
        (row["dataset"], row["question_id"]): row["revised_evidence"]
        for row in csv.DictReader((OUT / "phase3b_annotations.csv").open(encoding="utf-8"))
        if row["hop"] == "1" and row["dataset"] in {"calibration", "development"}
    }
    all_ids = [qid for _split, qid in phase3]
    group_ids = connected_group_ids(all_ids)
    for key, item in phase3.items():
        hop = item["hops"][0]
        preview = hop["features_preview"]
        features.append(
            {
                "dataset": key[0],
                "question_id": key[1],
                "hop": 1,
                "group_id": group_ids[key[1]],
                "sufficiency_logit": preview.get("sufficiency_logit", hop["evidence_sufficiency"]["yes_logprob"] - hop["evidence_sufficiency"]["no_logprob"]),
                "dense_max_score": preview["dense_max_score"],
                "dense_score_margin": preview["dense_score_margin"],
                "retriever_agreement": preview["retriever_agreement"],
                "question_token_recall": preview["question_token_recall"],
                "raw_sufficiency_score": hop["evidence_sufficiency"]["score"],
                "evidence_label": labels.get(key, ""),
            }
        )
    for row in rows:
        if not row["hop2_attempted"]:
            continue
        hop = base[row["question_id"]]["hops"][1]
        preview = hop["features_preview"]
        features.append(
            {
                "dataset": "development",
                "question_id": row["question_id"],
                "hop": 2,
                "group_id": row["group_id"],
                "sufficiency_logit": preview["sufficiency_logit"],
                "dense_max_score": preview["dense_max_score"],
                "dense_score_margin": preview["dense_score_margin"],
                "retriever_agreement": preview["retriever_agreement"],
                "question_token_recall": preview["question_token_recall"],
                "raw_sufficiency_score": hop["evidence_sufficiency"]["score"],
                "evidence_label": row["hop2_evidence"],
            }
        )
    with (OUT / "phase3b_features.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=feature_fields)
        writer.writeheader()
        writer.writerows(features)
    predictions = list(csv.DictReader((OUT / "phase3b_classifier_predictions.csv").open(encoding="utf-8")))
    predictions = [row for row in predictions if row.get("split_role") != "applied_to_hop2"]
    for row in rows:
        if not row["hop2_attempted"]:
            continue
        hop = base[row["question_id"]]["hops"][1]
        preview = hop["features_preview"]
        values = {
            "S1": apply_model(spec["S1"], [preview["sufficiency_logit"]]),
            "S2": apply_model(spec["S2"], [preview["dense_max_score"], preview["dense_score_margin"], preview["retriever_agreement"], preview["question_token_recall"]]),
            "S3": apply_model(
                spec["S3"],
                [preview["sufficiency_logit"], preview["dense_max_score"], preview["dense_score_margin"], preview["retriever_agreement"], preview["question_token_recall"]],
            ),
        }
        predictions.append(
            {
                "dataset": "development",
                "question_id": row["question_id"],
                "split_role": "applied_to_hop2",
                "fold_id": "",
                "group_id": row["group_id"],
                "label": row["hop2_evidence"],
                "raw_score": hop["evidence_sufficiency"]["score"],
                "S0": spec["S1"]["train_prevalence"],
                "S1": values["S1"],
                "S2": values["S2"],
                "S3": values["S3"],
            }
        )
    with (OUT / "phase3b_classifier_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)


def _annotation(dataset: str, qid: str, hop: int, label: dict, provenance: str) -> dict:
    return {
        "dataset": dataset,
        "question_id": qid,
        "hop": hop,
        "original_evidence": "",
        "revised_evidence": label["label"],
        "revision_explanation": label.get("justification") or "",
        "provenance": provenance,
        "original_justification": "",
        "semantic_correctness": "",
        "semantic_error_flag": 0,
        "question_quality": "",
        "reference_answer_quality": "",
        "support_recall_at_3": "",
        "annotation_status": "provisional",
    }


def _figures(summary: dict, rows: list[dict]) -> None:
    predictions = [
        row
        for row in csv.DictReader((OUT / "phase3b_classifier_predictions.csv").open(encoding="utf-8"))
        if row["split_role"] == "calibration_out_of_fold" and row["label"] in {"sufficient", "insufficient"}
    ]
    y = np.array([1 if row["label"] == "sufficient" else 0 for row in predictions])
    s1 = np.array([float(row["S1"]) for row in predictions])
    raw = np.array([float(row["raw_score"]) for row in predictions])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    for scores, name in ((s1, "S1 calibrated logit"), (raw, "Raw sufficiency score")):
        order = np.argsort(scores)
        bins = np.array_split(order, 8)
        xs, ys = [], []
        for chosen in bins:
            if len(chosen) == 0:
                continue
            xs.append(float(scores[chosen].mean()))
            ys.append(float(y[chosen].mean()))
        ax.plot(xs, ys, marker="o", label=name)
    ax.plot([0, 1], [0, 1], color="0.5", linestyle="--", label="Perfect calibration")
    ax.set_xlabel("Predicted probability of sufficient evidence")
    ax.set_ylabel("Observed frequency")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Calibration of first-hop evidence sufficiency")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "phase3b_calibration_curve.png", dpi=200)
    plt.close(fig)

    transitions = ["recovered", "unsuccessful", "retained", "regressed", "ambiguous_context"]
    labels = ["Insufficient to sufficient", "Stayed insufficient", "Stayed sufficient", "Sufficient to insufficient", "Ambiguous context"]
    counts = [sum(row["transition"] == name for row in rows) for name in transitions]
    low = [row for row in rows if row["lowest_20"]]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.4))
    axes[0].barh(labels[::-1], counts[::-1], color="#2c5f8a")
    axes[0].set_xlabel("Development questions")
    axes[0].set_title("Evidence after reranking")
    changes = [
        np.mean([row["final_em_r1"] - row["final_em_r0"] for row in rows]),
        np.mean([row["final_em_r1"] - row["final_em_r0"] for row in low]),
    ]
    axes[1].bar(["All 100 questions", "Lowest 20% sufficiency"], changes, color=["#8aa0b4", "#2c5f8a"])
    axes[1].axhline(0, color="0.4", linewidth=0.8)
    axes[1].set_ylabel("Change in final exact match")
    axes[1].set_title("Selective versus universal recovery")
    fig.tight_layout()
    fig.savefig(OUT / "phase3b_recovery_analysis.png", dpi=200)
    plt.close(fig)


def _examples(rows, base, recovery, hop1, hop2_labels, recovery_labels) -> dict:
    def pack(qid: str, trajectory: dict, hop_index: int, evidence: str) -> dict:
        hop = trajectory["hops"][hop_index]
        return {
            "question_id": qid,
            "subquestion": hop["question"],
            "evidence": evidence,
            "titles": [item["title"] for item in hop["retrieved"]],
            "passages": [item["text"][:500] for item in hop["retrieved"]],
            "prediction": (hop.get("generation") or {}).get("parsed_answer"),
            "support_recall": trajectory["evaluation"]["hop1_support_recall_at_3"] if hop_index == 0 else trajectory["evaluation"].get("hop2_support_recall_at_3"),
            "justification": recovery_labels.get(qid, hop2_labels.get(qid, {})).get("justification", hop1[qid]["revision_explanation"] or hop1[qid]["original_justification"]),
        }

    recovered = next(row["question_id"] for row in rows if row["transition"] == "recovered" and row["support_r0"] == 0)
    extraction = next((row["question_id"] for row in rows if row["extraction_type_failure"] and row["transition"] == "unsuccessful"), None)
    reader = next(row["question_id"] for row in rows if row["reader_abstention"])
    regression = next((row["question_id"] for row in rows if row["final_em_r1"] < row["final_em_r0"]), None)
    return {
        "recovered_missing_evidence": {"baseline": pack(recovered, base[recovered], 0, hop1[recovered]["revised_evidence"]), "recovery": pack(recovered, recovery[recovered], 0, recovery_labels[recovered]["label"])},
        "extraction_failure": None if extraction is None else pack(extraction, base[extraction], 0, hop1[extraction]["revised_evidence"]),
        "reader_failure": pack(reader, base[reader], 0, hop1[reader]["revised_evidence"]),
        "final_answer_regression": None if regression is None else {"baseline": pack(regression, base[regression], 0, hop1[regression]["revised_evidence"]), "recovery": pack(regression, recovery[regression], 0, recovery_labels[regression]["label"])},
    }


if __name__ == "__main__":
    main()
