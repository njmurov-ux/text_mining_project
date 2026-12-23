"""Join the Phase 5 human evidence review and compute agreement and calibration metrics.

The completed review file was saved by a spreadsheet as semicolon-separated text.
One row lost a closing quote, so its human fields are recovered from the shifted
columns. Sampling weights estimate ordinary R00 population quantities. Human
ambiguous contexts are excluded from binary calibration metrics.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import dump_json
from src.phase4 import binary_log_loss

OUT = REPO_ROOT / "artifacts" / "phase5"
LABELS = ("sufficient", "insufficient", "ambiguous")
CLIP = 1e-6
REPAIRED_REVIEW_ID = "H77D46C8"


def read_csv(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8-sig")
    first = raw.splitlines()[0]
    delimiter = ";" if first.count(";") > first.count(",") else ","
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def normalize_label(value: str | None) -> str:
    return (value or "").strip().lower()


def recover_completed_row(row: dict) -> dict:
    recovered = dict(row)
    label = normalize_label(row.get("human_evidence_label"))
    if label in LABELS:
        recovered["human_evidence_label"] = label
        recovered["human_confidence"] = normalize_label(row.get("human_confidence"))
        recovered["parse_repair"] = False
        return recovered
    if row.get("review_id") != REPAIRED_REVIEW_ID:
        raise SystemExit(f"Unrecognized human label for {row.get('review_id')}: {row.get('human_evidence_label')}")
    shifted_label = normalize_label(row.get("human_confidence"))
    shifted_confidence = normalize_label(row.get("human_justification"))
    shifted_justification = (row.get("") or "").strip()
    if shifted_label not in LABELS or shifted_confidence not in {"high", "medium", "low"} or not shifted_justification:
        raise SystemExit("The shifted Aeacides row could not be repaired from the completed file.")
    recovered["human_answer"] = (row.get("human_evidence_label") or "").strip()
    recovered["human_evidence_label"] = shifted_label
    recovered["human_confidence"] = shifted_confidence
    recovered["human_justification"] = shifted_justification
    recovered["parse_repair"] = True
    recovered["parse_repair_note"] = (
        "Spreadsheet export left passage_3_text unclosed, so the human answer, label, "
        "confidence, and justification shifted one column to the right."
    )
    return recovered


def weighted_mean(values: list[float], weights: list[float]) -> float | None:
    if not values:
        return None
    total = float(sum(weights))
    if total <= 0:
        return None
    return float(sum(value * weight for value, weight in zip(values, weights)) / total)


def agreement_block(rows: list[dict]) -> dict:
    n = len(rows)
    agree = [row["provisional_evidence_label"] == row["human_evidence_label"] for row in rows]
    weights = [row["sampling_weight"] for row in rows]
    return {
        "n": n,
        "n_agree": int(sum(agree)),
        "unweighted_agreement": None if n == 0 else sum(agree) / n,
        "weighted_agreement": weighted_mean([1.0 if item else 0.0 for item in agree], weights),
        "weight_sum": float(sum(weights)),
    }


def kappa_block(rows: list[dict], weighted: bool = False) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0, "observed_agreement": None, "expected_agreement": None, "cohens_kappa": None}
    if weighted:
        weights = [row["sampling_weight"] for row in rows]
        total = float(sum(weights))
        observed = sum(
            row["sampling_weight"]
            for row in rows
            if row["provisional_evidence_label"] == row["human_evidence_label"]
        ) / total
        expected = 0.0
        for label in LABELS:
            p_auto = sum(row["sampling_weight"] for row in rows if row["provisional_evidence_label"] == label) / total
            p_human = sum(row["sampling_weight"] for row in rows if row["human_evidence_label"] == label) / total
            expected += p_auto * p_human
    else:
        observed = sum(row["provisional_evidence_label"] == row["human_evidence_label"] for row in rows) / n
        expected = 0.0
        for label in LABELS:
            p_auto = sum(row["provisional_evidence_label"] == label for row in rows) / n
            p_human = sum(row["human_evidence_label"] == label for row in rows) / n
            expected += p_auto * p_human
    kappa = None if expected == 1 else (observed - expected) / (1 - expected)
    return {
        "n": n,
        "observed_agreement": observed,
        "expected_agreement": expected,
        "cohens_kappa": kappa,
        "weighted": weighted,
    }


def confusion(rows: list[dict]) -> dict:
    matrix = {auto: {human: 0 for human in LABELS} for auto in LABELS}
    for row in rows:
        matrix[row["provisional_evidence_label"]][row["human_evidence_label"]] += 1
    return matrix


def brier(labels: np.ndarray, probability: np.ndarray) -> float:
    return float(np.mean((probability - labels) ** 2))


def weighted_brier(labels: np.ndarray, probability: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(weights * (probability - labels) ** 2) / np.sum(weights))


def weighted_log_loss(labels: np.ndarray, probability: np.ndarray, weights: np.ndarray) -> float:
    clipped = np.clip(probability, CLIP, 1 - CLIP)
    losses = -(labels * np.log(clipped) + (1 - labels) * np.log(1 - clipped))
    return float(np.sum(weights * losses) / np.sum(weights))


def calibration_scores(rows: list[dict], score_names: list[str]) -> dict:
    labels = np.asarray([1.0 if row["human_evidence_label"] == "sufficient" else 0.0 for row in rows], dtype=float)
    weights = np.asarray([row["sampling_weight"] for row in rows], dtype=float)
    n_sufficient = int(labels.sum())
    n_insufficient = int(len(labels) - n_sufficient)
    both_classes = n_sufficient >= 2 and n_insufficient >= 2
    result = {
        "n": len(rows),
        "n_sufficient": n_sufficient,
        "n_insufficient": n_insufficient,
        "weight_sum": float(weights.sum()) if len(rows) else 0.0,
        "auroc_eligible": both_classes,
        "scores": {},
    }
    for name in score_names:
        probability = np.asarray([row[name] for row in rows], dtype=float)
        block = {
            "brier": None if not rows else brier(labels, probability),
            "weighted_brier": None if not rows else weighted_brier(labels, probability, weights),
            "log_loss": None if not rows else float(binary_log_loss(labels, probability)),
            "weighted_log_loss": None if not rows else weighted_log_loss(labels, probability, weights),
            "mean_probability": None if not rows else float(probability.mean()),
            "weighted_mean_probability": None if not rows else weighted_mean(probability.tolist(), weights.tolist()),
            "auroc": None if not both_classes else float(roc_auc_score(labels, probability)),
        }
        result["scores"][name] = block
    if rows:
        result["observed_sufficient_rate"] = float(labels.mean())
        result["weighted_observed_sufficient_rate"] = weighted_mean(labels.tolist(), weights.tolist())
    return result


def brier_differences(block: dict, pairs: list[tuple[str, str]]) -> dict:
    differences = {}
    for left, right in pairs:
        left_scores = block["scores"][left]
        right_scores = block["scores"][right]
        differences[f"{right}_minus_{left}"] = {
            "unweighted_brier": None
            if left_scores["brier"] is None
            else right_scores["brier"] - left_scores["brier"],
            "weighted_brier": None
            if left_scores["weighted_brier"] is None
            else right_scores["weighted_brier"] - left_scores["weighted_brier"],
            "unweighted_log_loss": None
            if left_scores["log_loss"] is None
            else right_scores["log_loss"] - left_scores["log_loss"],
        }
    return differences


def main() -> None:
    completed = [recover_completed_row(row) for row in read_csv(OUT / "phase5_human_evidence_review_completed.csv")]
    key_rows = {row["review_id"]: row for row in read_csv(OUT / "phase5_human_evidence_review_key.csv")}
    notes = {row["context_key"]: row for row in read_csv(OUT / "phase5_evidence_annotations.csv")}
    if len(completed) != 60 or len(key_rows) != 60:
        raise SystemExit(f"Expected 60 completed and key rows, found {len(completed)} and {len(key_rows)}.")

    joined = []
    for row in completed:
        review_id = row["review_id"].strip()
        if review_id not in key_rows:
            raise SystemExit(f"Completed review_id {review_id} is missing from the key.")
        mapped = key_rows[review_id]
        human = normalize_label(row["human_evidence_label"])
        provisional = mapped["provisional_evidence_label"]
        if human not in LABELS or provisional not in LABELS:
            raise SystemExit(f"Invalid labels for {review_id}: {provisional} / {human}")
        joined.append(
            {
                "review_id": review_id,
                "question_id": mapped["question_id"],
                "group_id": mapped["group_id"],
                "context_key": mapped["context_key"],
                "hop": int(mapped["hop"]),
                "hop_question": row["hop_question"],
                "provisional_evidence_label": provisional,
                "human_evidence_label": human,
                "human_confidence": normalize_label(row["human_confidence"]),
                "human_answer": (row.get("human_answer") or "").strip(),
                "human_justification": (row.get("human_justification") or "").strip(),
                "provisional_justification": (notes[mapped["context_key"]].get("justification") or "").strip(),
                "raw_probability": float(mapped["raw_probability"]),
                "s1_probability": float(mapped["s1_probability"]),
                "s1_adjusted_probability": None
                if mapped["s1_adjusted_probability"] == ""
                else float(mapped["s1_adjusted_probability"]),
                "stratum_population_size": int(mapped["stratum_population_size"]),
                "stratum_sample_size": int(mapped["stratum_sample_size"]),
                "sampling_weight": float(mapped["sampling_weight"]),
                "parse_repair": bool(row.get("parse_repair")),
            }
        )

    disagreements = [row for row in joined if row["provisional_evidence_label"] != row["human_evidence_label"]]
    hop_rows = {1: [row for row in joined if row["hop"] == 1], 2: [row for row in joined if row["hop"] == 2]}
    category_rows = {label: [row for row in joined if row["provisional_evidence_label"] == label] for label in LABELS}

    definite_human = [row for row in joined if row["human_evidence_label"] in {"sufficient", "insufficient"}]
    hop1_eligible = [row for row in definite_human if row["hop"] == 1]
    hop2_eligible = [row for row in definite_human if row["hop"] == 2]
    hop1_cal = calibration_scores(hop1_eligible, ["raw_probability", "s1_probability"])
    hop2_cal = calibration_scores(hop2_eligible, ["raw_probability", "s1_probability", "s1_adjusted_probability"])

    both_definite = [
        row
        for row in joined
        if row["provisional_evidence_label"] in {"sufficient", "insufficient"}
        and row["human_evidence_label"] in {"sufficient", "insufficient"}
    ]

    underestimate = [
        row
        for row in joined
        if row["human_evidence_label"] == "sufficient" and row["provisional_evidence_label"] != "sufficient"
    ]
    overestimate = [
        row
        for row in joined
        if row["provisional_evidence_label"] == "sufficient" and row["human_evidence_label"] != "sufficient"
    ]
    multiple_answer = [
        row
        for row in joined
        if row["provisional_evidence_label"] == "ambiguous" and row["human_evidence_label"] == "sufficient"
    ]

    metrics = {
        "n_reviewed": 60,
        "n_parse_repairs": sum(row["parse_repair"] for row in joined),
        "parse_repairs": [
            {
                "review_id": row["review_id"],
                "human_evidence_label": row["human_evidence_label"],
                "human_confidence": row["human_confidence"],
                "human_answer": row["human_answer"],
                "human_justification": row["human_justification"],
            }
            for row in joined
            if row["parse_repair"]
        ],
        "human_label_counts": dict(Counter(row["human_evidence_label"] for row in joined)),
        "provisional_label_counts": dict(Counter(row["provisional_evidence_label"] for row in joined)),
        "human_confidence_counts": dict(Counter(row["human_confidence"] for row in joined)),
        "agreement": {
            "overall_sample": agreement_block(joined),
            "overall_kappa_unweighted": kappa_block(joined, weighted=False),
            "overall_kappa_weighted": kappa_block(joined, weighted=True),
            "by_hop": {str(hop): agreement_block(rows) | {"kappa": kappa_block(rows)} for hop, rows in hop_rows.items()},
            "by_provisional_category": {
                label: agreement_block(rows)
                | {
                    "human_labels": dict(Counter(row["human_evidence_label"] for row in rows)),
                    "kappa_not_reported": "The provisional label is constant inside this category.",
                }
                for label, rows in category_rows.items()
            },
            "by_hop_and_provisional_category": {
                f"hop{hop}_{label}": agreement_block(
                    [row for row in joined if row["hop"] == hop and row["provisional_evidence_label"] == label]
                )
                for hop in (1, 2)
                for label in LABELS
            },
            "both_definite": agreement_block(both_definite) | {"kappa": kappa_block(both_definite)},
            "by_human_confidence": {
                level: agreement_block([row for row in joined if row["human_confidence"] == level])
                for level in ("high", "medium", "low")
            },
            "confusion_matrix_rows_provisional_columns_human": confusion(joined),
            "confusion_matrix_by_hop": {str(hop): confusion(rows) for hop, rows in hop_rows.items()},
        },
        "disagreement_patterns": {
            "n_disagree": len(disagreements),
            "transitions": dict(
                Counter(
                    f"{row['provisional_evidence_label']}->{row['human_evidence_label']}" for row in disagreements
                )
            ),
            "underestimate_sufficiency": {
                "definition": "Human sufficient, provisional insufficient or ambiguous.",
                "n": len(underestimate),
                "review_ids": [row["review_id"] for row in underestimate],
            },
            "overestimate_sufficiency": {
                "definition": "Provisional sufficient, human insufficient or ambiguous.",
                "n": len(overestimate),
                "review_ids": [row["review_id"] for row in overestimate],
            },
            "multiple_answers_provisional_ambiguous_human_sufficient": {
                "n": len(multiple_answer),
                "review_ids": [row["review_id"] for row in multiple_answer],
            },
            "cases": [
                {
                    "review_id": row["review_id"],
                    "hop": row["hop"],
                    "hop_question": row["hop_question"],
                    "provisional_evidence_label": row["provisional_evidence_label"],
                    "human_evidence_label": row["human_evidence_label"],
                    "human_confidence": row["human_confidence"],
                    "human_answer": row["human_answer"],
                    "human_justification": row["human_justification"],
                    "provisional_justification": row["provisional_justification"],
                }
                for row in disagreements
            ],
        },
        "calibration": {
            "target": "human_evidence_label",
            "exclusion": "Human ambiguous contexts are excluded. Provisionally ambiguous contexts with a definite human label are included.",
            "log_loss_clip": [CLIP, 1 - CLIP],
            "hop1": hop1_cal
            | {
                "n_human_ambiguous_excluded": sum(
                    row["hop"] == 1 and row["human_evidence_label"] == "ambiguous" for row in joined
                ),
                "n_provisional_ambiguous_included": sum(
                    row["hop"] == 1
                    and row["provisional_evidence_label"] == "ambiguous"
                    and row["human_evidence_label"] != "ambiguous"
                    for row in joined
                ),
                "brier_differences": brier_differences(hop1_cal, [("raw_probability", "s1_probability")]),
            },
            "hop2": hop2_cal
            | {
                "n_human_ambiguous_excluded": sum(
                    row["hop"] == 2 and row["human_evidence_label"] == "ambiguous" for row in joined
                ),
                "n_provisional_ambiguous_included": sum(
                    row["hop"] == 2
                    and row["provisional_evidence_label"] == "ambiguous"
                    and row["human_evidence_label"] != "ambiguous"
                    for row in joined
                ),
                "brier_differences": brier_differences(
                    hop2_cal,
                    [
                        ("raw_probability", "s1_probability"),
                        ("raw_probability", "s1_adjusted_probability"),
                        ("s1_probability", "s1_adjusted_probability"),
                    ],
                ),
            },
        },
        "weighting": {
            "estimator": "Hájek ratio: sum(weight * value) / sum(weight)",
            "weight": "stratum population size / stratum sample size",
            "population": "717 ordinary R00 contexts: 400 hop-1 and 317 hop-2 contexts reached under R00",
            "note": "Unweighted figures describe the disproportionately stratified review sample. Weighted figures estimate the ordinary R00 population.",
        },
    }
    dump_json(OUT / "phase5_human_validation_metrics.json", metrics)
    print(json.dumps(
        {
            "agreement": metrics["agreement"]["overall_sample"],
            "kappa": metrics["agreement"]["overall_kappa_unweighted"],
            "weighted_kappa": metrics["agreement"]["overall_kappa_weighted"],
            "hop1": metrics["agreement"]["by_hop"]["1"],
            "hop2": metrics["agreement"]["by_hop"]["2"],
            "categories": {
                label: {
                    "n_agree": metrics["agreement"]["by_provisional_category"][label]["n_agree"],
                    "n": metrics["agreement"]["by_provisional_category"][label]["n"],
                    "human_labels": metrics["agreement"]["by_provisional_category"][label]["human_labels"],
                }
                for label in LABELS
            },
            "confusion": metrics["agreement"]["confusion_matrix_rows_provisional_columns_human"],
            "n_disagree": metrics["disagreement_patterns"]["n_disagree"],
            "transitions": metrics["disagreement_patterns"]["transitions"],
            "underestimate": metrics["disagreement_patterns"]["underestimate_sufficiency"]["n"],
            "overestimate": metrics["disagreement_patterns"]["overestimate_sufficiency"]["n"],
            "multiple": metrics["disagreement_patterns"]["multiple_answers_provisional_ambiguous_human_sufficient"]["n"],
            "human_counts": metrics["human_label_counts"],
            "confidence": metrics["human_confidence_counts"],
            "hop1_cal_n": hop1_cal["n"],
            "hop1_classes": [hop1_cal["n_sufficient"], hop1_cal["n_insufficient"]],
            "hop1_brier": {name: hop1_cal["scores"][name]["brier"] for name in hop1_cal["scores"]},
            "hop1_weighted_brier": {name: hop1_cal["scores"][name]["weighted_brier"] for name in hop1_cal["scores"]},
            "hop1_log_loss": {name: hop1_cal["scores"][name]["log_loss"] for name in hop1_cal["scores"]},
            "hop1_auroc": {name: hop1_cal["scores"][name]["auroc"] for name in hop1_cal["scores"]},
            "hop2_cal_n": hop2_cal["n"],
            "hop2_classes": [hop2_cal["n_sufficient"], hop2_cal["n_insufficient"]],
            "hop2_brier": {name: hop2_cal["scores"][name]["brier"] for name in hop2_cal["scores"]},
            "hop2_weighted_brier": {name: hop2_cal["scores"][name]["weighted_brier"] for name in hop2_cal["scores"]},
            "hop2_log_loss": {name: hop2_cal["scores"][name]["log_loss"] for name in hop2_cal["scores"]},
            "hop2_auroc": {name: hop2_cal["scores"][name]["auroc"] for name in hop2_cal["scores"]},
            "hop1_diff": metrics["calibration"]["hop1"]["brier_differences"],
            "hop2_diff": metrics["calibration"]["hop2"]["brier_differences"],
            "both_definite": metrics["agreement"]["both_definite"],
            "confidence_agreement": metrics["agreement"]["by_human_confidence"],
            "hop_category": metrics["agreement"]["by_hop_and_provisional_category"],
            "parse_repairs": metrics["n_parse_repairs"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
