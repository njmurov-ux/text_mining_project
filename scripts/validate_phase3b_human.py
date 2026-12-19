"""Join the blinded human review to the Phase 3b labels and refit S1.

Human labels replace the provisional label only for the 123 reviewed hop-1
contexts. Unreviewed contexts keep the Phase 3b revised label. Agreement on the
review sample is not an estimate for the full calibration and development sets,
because that sample takes every insufficient and ambiguous context and only 20
sufficient contexts.
"""

from __future__ import annotations

import csv
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analyze_phase3b import fit_models, hop1_records, summarize
from src.common import dump_json
from src.phase3 import connected_group_ids, grouped_resample_indices
from src.phase3b import SEED, binary_sufficiency, score_probabilities

OUT = REPO_ROOT / "artifacts" / "phase3b"
LABELS = ("sufficient", "insufficient", "ambiguous")
EXPECTED_REVIEW = 123

# Disagreement types are assigned from the subquestion, the passages, and the
# two written justifications. They describe the review sample only.
DISAGREEMENT_TYPES = {
    "2hop__171922_90536": "multiple_stated_answers",
    "2hop__180158_92444": "multiple_stated_answers",
    "2hop__251426_55948": "multiple_stated_answers",
    "2hop__445594_77937": "multiple_stated_answers",
    "2hop__446714_84477": "multiple_stated_answers",
    "2hop__734425_46283": "multiple_stated_answers",
    "2hop__752834_90536": "multiple_stated_answers",
    "2hop__814145_7606": "multiple_stated_answers",
    "2hop__820059_26382": "multiple_stated_answers",
    "2hop__91724_64652": "multiple_stated_answers",
    "2hop__863824_91422": "current_value_versus_history",
    "2hop__685392_91983": "answer_granularity",
    "2hop__143039_20122": "stated_answer_automatic_kept_ambiguous",
    "2hop__27670_27669": "stated_answer_automatic_kept_ambiguous",
    "2hop__64129_25092": "underspecified_question",
    "2hop__89126_52135": "underspecified_question",
    "2hop__100474_35202": "inference_beyond_stated_fact",
    "2hop__101936_23142": "inference_beyond_stated_fact",
    "2hop__264617_351187": "inference_beyond_stated_fact",
    "2hop__31240_59695": "inference_beyond_stated_fact",
    "2hop__560264_55584": "entity_name_mismatch",
    "2hop__13965_14002": "missing_relation_human_stricter",
    "2hop__161414_54206": "missing_relation_human_stricter",
    "2hop__49056_134827": "question_target_unclear",
}


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def cohens_kappa(left: list[str], right: list[str], labels: tuple[str, ...] = LABELS) -> dict:
    n = len(left)
    if n == 0 or n != len(right):
        raise ValueError("Kappa needs two aligned non-empty label lists.")
    observed = sum(a == b for a, b in zip(left, right)) / n
    expected = 0.0
    for label in labels:
        expected += (sum(a == label for a in left) / n) * (sum(b == label for b in right) / n)
    kappa = None if expected == 1 else (observed - expected) / (1 - expected)
    return {
        "n": n,
        "percentage_agreement": observed,
        "n_agree": int(sum(a == b for a, b in zip(left, right))),
        "expected_agreement": expected,
        "cohens_kappa": kappa,
    }


def confusion(automatic: list[str], human: list[str]) -> dict:
    matrix = {row: {column: 0 for column in LABELS} for row in LABELS}
    for auto, review in zip(automatic, human):
        matrix[auto][review] += 1
    return matrix


def agreement_by_category(automatic: list[str], human: list[str]) -> dict:
    result = {}
    for label in LABELS:
        index = [i for i, value in enumerate(automatic) if value == label]
        agree = sum(human[i] == label for i in index)
        result[label] = {
            "n": len(index),
            "n_agree": agree,
            "percentage_agreement": None if not index else agree / len(index),
            "human_labels": dict(Counter(human[i] for i in index)),
        }
    return result


def metric_interval(y: np.ndarray, probability: np.ndarray, groups: list[str], draws: int = 5000) -> dict:
    rng = np.random.default_rng(SEED)
    auroc = []
    brier = []
    excluded = 0
    clipped = np.clip(probability, 1e-6, 1 - 1e-6)
    for _ in range(draws):
        take = grouped_resample_indices(groups, rng)
        y_s = y[take]
        p_s = probability[take]
        brier.append(float(np.mean((clipped[take] - y_s) ** 2)))
        if len(np.unique(y_s)) < 2:
            excluded += 1
            continue
        from sklearn.metrics import roc_auc_score

        auroc.append(float(roc_auc_score(y_s, p_s)))

    def ci(values: list[float]) -> list[float] | None:
        if not values:
            return None
        lo, hi = np.quantile(np.asarray(values), [0.025, 0.975])
        return [float(lo), float(hi)]

    return {
        "draws": draws,
        "seed": SEED,
        "auroc_ci95": ci(auroc),
        "brier_ci95": ci(brier),
        "auroc_one_class_draws_excluded": excluded,
        "interpretation": (
            "Grouped bootstrap of fixed predictions. This is evaluation uncertainty. "
            "It does not refit the model or redraw the annotations."
        ),
    }


def paired_development_brier(y: np.ndarray, s0: np.ndarray, s1: np.ndarray, groups: list[str]) -> dict:
    from src.phase3b import paired_brier_interval

    return paired_brier_interval(y, s0, s1, groups)


def load_review() -> tuple[list[dict], dict[str, dict], dict[str, dict]]:
    human_rows = _read_csv(OUT / "phase3b_human_review_completed.csv")
    if len(human_rows) != EXPECTED_REVIEW:
        raise SystemExit(f"Expected {EXPECTED_REVIEW} human rows, found {len(human_rows)}.")
    ids = [row["question_id"] for row in human_rows]
    if len(set(ids)) != EXPECTED_REVIEW:
        raise SystemExit("Human review file has duplicate question ids.")
    for row in human_rows:
        label = (row.get("reviewer_label") or "").strip()
        if label not in LABELS:
            raise SystemExit(f"Missing or invalid human label for {row['question_id']}: {label!r}")
        row["reviewer_label"] = label
    annotations = {
        row["question_id"]: row
        for row in _read_csv(OUT / "phase3b_annotations.csv")
        if row["hop"] == "1" and row["dataset"] in {"calibration", "development"}
    }
    review = {
        row["question_id"]: row
        for row in _read_csv(OUT / "phase3b_annotation_review.csv")
        if row["review_track"] == "evidence"
    }
    missing = [qid for qid in ids if qid not in annotations or qid not in review]
    if missing:
        raise SystemExit(f"Human ids missing from the Phase 3b files: {missing}")
    unseen = sorted(set(review) - set(ids))
    if unseen:
        raise SystemExit(f"Review-queue ids missing from the human file: {unseen}")
    return human_rows, annotations, review


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    human_rows, annotations, review = load_review()
    human = {row["question_id"]: row for row in human_rows}

    joined = []
    for row in human_rows:
        qid = row["question_id"]
        ann = annotations[qid]
        joined.append(
            {
                "question_id": qid,
                "dataset": ann["dataset"],
                "review_stratum": review[qid]["review_reason"],
                "original_evidence": ann["original_evidence"],
                "revised_evidence": ann["revised_evidence"],
                "human_evidence": row["reviewer_label"],
                "human_confidence": row.get("reviewer_confidence", ""),
                "human_notes": row.get("reviewer_notes", ""),
            }
        )

    original = [row["original_evidence"] for row in joined]
    revised = [row["revised_evidence"] for row in joined]
    human_labels = [row["human_evidence"] for row in joined]

    disagreements = []
    for row in joined:
        if row["human_evidence"] == row["revised_evidence"]:
            continue
        kind = DISAGREEMENT_TYPES.get(row["question_id"])
        if kind is None:
            raise SystemExit(f"Unclassified disagreement {row['question_id']}")
        disagreements.append({**row, "disagreement_type": kind, "subquestion": review[row["question_id"]]["subquestion"]})
    unused = sorted(set(DISAGREEMENT_TYPES) - {row["question_id"] for row in disagreements})
    if unused:
        raise SystemExit(f"Disagreement map includes ids that now agree: {unused}")

    records = hop1_records()
    revised_by_id = {qid: row["revised_evidence"] for qid, row in annotations.items()}
    for row in records:
        qid = row["question_id"]
        row["original_evidence"] = annotations[qid]["original_evidence"]
        row["revised_evidence"] = revised_by_id[qid]
        reviewed = human.get(qid)
        if reviewed is None:
            row["validated_evidence"] = row["revised_evidence"]
            row["label_source"] = "provisional_unreviewed"
            row["human_evidence"] = ""
            row["human_confidence"] = ""
            row["human_notes"] = ""
            row["review_stratum"] = ""
        else:
            row["validated_evidence"] = reviewed["reviewer_label"]
            row["label_source"] = "human_review"
            row["human_evidence"] = reviewed["reviewer_label"]
            row["human_confidence"] = reviewed.get("reviewer_confidence", "")
            row["human_notes"] = reviewed.get("reviewer_notes", "")
            row["review_stratum"] = review[qid]["review_reason"]
        row["label"] = row["validated_evidence"]

    fitted = fit_models(records, "label")
    metrics = summarize(fitted)

    dev_groups_map = connected_group_ids([row["question_id"] for row in records if row["dataset"] == "development"])
    dev_groups = [dev_groups_map[row["question_id"]] for row in fitted["development"]]
    cal_groups = [fitted["groups"][row["question_id"]] for row in fitted["eligible"]]
    s1_oof = fitted["models"]["S1"]["oof"]
    s0_oof = fitted["models"]["S1"]["s0"]
    dev_s1 = fitted["dev_predictions"]["S1"]
    dev_s0 = np.full(len(fitted["dev_y"]), fitted["s0_development"])

    intervals = {
        "calibration_s1": metric_interval(fitted["y"], s1_oof, cal_groups),
        "development_s1": metric_interval(fitted["dev_y"], dev_s1, dev_groups),
        "development_s1_minus_s0": paired_development_brier(fitted["dev_y"], dev_s0, dev_s1, dev_groups),
    }

    phase3b = json.loads((OUT / "phase3b_metrics.json").read_text(encoding="utf-8"))
    previous = phase3b["calibration_and_development"]

    label_counts = {
        "validated_all_hop1": dict(Counter(row["validated_evidence"] for row in records)),
        "validated_calibration": dict(Counter(row["validated_evidence"] for row in records if row["dataset"] == "calibration")),
        "validated_development": dict(Counter(row["validated_evidence"] for row in records if row["dataset"] == "development")),
        "phase3b_revised_calibration": dict(Counter(row["revised_evidence"] for row in records if row["dataset"] == "calibration")),
        "phase3b_revised_development": dict(Counter(row["revised_evidence"] for row in records if row["dataset"] == "development")),
        "human_review": dict(Counter(human_labels)),
        "review_by_split": dict(Counter(row["dataset"] for row in joined)),
        "review_by_stratum": dict(Counter(row["review_stratum"] for row in joined)),
        "human_confidence": dict(Counter(row["human_confidence"] for row in joined)),
    }

    changed = [
        {
            "question_id": row["question_id"],
            "dataset": row["dataset"],
            "revised_evidence": row["revised_evidence"],
            "validated_evidence": row["validated_evidence"],
        }
        for row in records
        if row["label_source"] == "human_review" and row["validated_evidence"] != row["revised_evidence"]
    ]

    definite_pairs = [
        (row["revised_evidence"], row["human_evidence"])
        for row in joined
        if row["revised_evidence"] in {"sufficient", "insufficient"} and row["human_evidence"] in {"sufficient", "insufficient"}
    ]

    payload = {
        "sample_design": {
            "n_reviewed": EXPECTED_REVIEW,
            "selection": (
                "All original insufficient contexts, all original ambiguous contexts, "
                "and a seed-20261217 sample of 20 original sufficient contexts."
            ),
            "not_a_dataset_estimate": (
                "Percentage agreement and Cohen's kappa describe this deliberately "
                "oversampled review set. They are not estimates of agreement on the "
                "full calibration and development sets."
            ),
            "blinded_inputs": "Subquestion and the three passages shown to the reader. Generated answers, reference answers, and automatic labels were withheld.",
        },
        "completeness": {
            "human_rows": len(human_rows),
            "unique_question_ids": len(human),
            "labels_in_allowed_set": True,
            "joined_to_original_and_revised": True,
        },
        "agreement_versus_revised": {
            **cohens_kappa(revised, human_labels),
            "confusion_matrix_rows_automatic_columns_human": confusion(revised, human_labels),
            "by_revised_category": agreement_by_category(revised, human_labels),
        },
        "agreement_versus_original": {
            **cohens_kappa(original, human_labels),
            "confusion_matrix_rows_automatic_columns_human": confusion(original, human_labels),
            "by_original_category": agreement_by_category(original, human_labels),
        },
        "agreement_by_review_stratum": {},
        "agreement_by_confidence": {},
        "binary_agreement_where_both_definite_versus_revised": cohens_kappa(
            [pair[0] for pair in definite_pairs],
            [pair[1] for pair in definite_pairs],
            labels=("sufficient", "insufficient"),
        ),
        "disagreements_versus_revised": {
            "n": len(disagreements),
            "by_type": dict(Counter(row["disagreement_type"] for row in disagreements)),
            "cases": disagreements,
        },
        "label_counts": label_counts,
        "label_changes_from_revised": changed,
        "s1_refit": {
            "protocol": (
                "Same S1 protocol as Phase 3b: L2 logistic regression, C=0.1, "
                "standardize on the training fold, no class weights, stratified "
                "grouped five-fold CV, groups built before dropping ambiguous rows, "
                "S0 prevalence from the training fold. Development fit on all eligible calibration rows."
            ),
            "label_rule": "Human label where the context was reviewed; Phase 3b revised label otherwise.",
            "n_human_labels_used": sum(row["label_source"] == "human_review" for row in records),
            "n_provisional_labels_retained": sum(row["label_source"] == "provisional_unreviewed" for row in records),
            "metrics": metrics,
            "intervals": intervals,
            "development_fit": fitted["specs"]["S1"],
        },
        "phase3b_comparison": {
            "calibration_s1_auroc": previous["calibration"]["S1"]["auroc"],
            "calibration_s1_brier": previous["calibration"]["S1"]["brier"],
            "calibration_s1_weighted_within_fold_auroc": previous["calibration"]["S1"]["weighted_within_fold_auroc"],
            "calibration_raw_auroc": previous["calibration"]["Raw"]["auroc"],
            "calibration_s0_brier": previous["calibration"]["S1"]["baseline_brier"],
            "calibration_s1_brier_difference_vs_s0_ci95": previous["brier_differences_vs_s0"]["S1"]["brier_difference_ci95"],
            "development_s1_auroc": previous["development"]["S1"]["auroc"],
            "development_s1_brier": previous["development"]["S1"]["brier"],
            "development_raw_brier": previous["development"]["Raw"]["brier"],
            "development_s0_brier": previous["development"]["S0"]["brier"],
            "development_n": previous["development"]["S1"]["n"],
            "development_n_insufficient": previous["development"]["S1"]["n_insufficient"],
            "sensitivity_s1_development_auroc": previous["sensitivity"]["S1"]["development"]["auroc"],
            "sensitivity_s1_development_brier": previous["sensitivity"]["S1"]["development"]["brier"],
        },
    }

    for stratum in ("insufficient", "ambiguous", "sufficient_sample"):
        subset = [row for row in joined if row["review_stratum"] == stratum]
        versus_original = cohens_kappa(
            [row["original_evidence"] for row in subset],
            [row["human_evidence"] for row in subset],
        )
        versus_revised = cohens_kappa(
            [row["revised_evidence"] for row in subset],
            [row["human_evidence"] for row in subset],
        )
        for block in (versus_original, versus_revised):
            block.pop("cohens_kappa", None)
            block.pop("expected_agreement", None)
        payload["agreement_by_review_stratum"][stratum] = {
            "versus_original": versus_original,
            "versus_revised": versus_revised,
            "human_labels": dict(Counter(row["human_evidence"] for row in subset)),
            "n_calibration": sum(row["dataset"] == "calibration" for row in subset),
            "n_development": sum(row["dataset"] == "development" for row in subset),
            "kappa_note": (
                "Kappa is omitted inside a review stratum because the automatic label is "
                "constant or nearly constant there. The three-class kappa is reported for the full review sample."
            ),
        }
    for confidence in ("high", "medium", "low"):
        subset = [row for row in joined if row["human_confidence"] == confidence]
        payload["agreement_by_confidence"][confidence] = cohens_kappa(
            [row["revised_evidence"] for row in subset],
            [row["human_evidence"] for row in subset],
        )

    fields = [
        "dataset",
        "question_id",
        "hop",
        "review_stratum",
        "original_evidence",
        "revised_evidence",
        "human_evidence",
        "human_confidence",
        "human_notes",
        "validated_evidence",
        "label_source",
        "agrees_with_original",
        "agrees_with_revised",
        "binary_label",
    ]
    ordered = sorted(records, key=lambda row: (row["dataset"], row["question_id"]))
    with (OUT / "phase3b_validated_annotations.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in ordered:
            binary = binary_sufficiency(row["validated_evidence"])
            writer.writerow(
                {
                    "dataset": row["dataset"],
                    "question_id": row["question_id"],
                    "hop": 1,
                    "review_stratum": row["review_stratum"],
                    "original_evidence": row["original_evidence"],
                    "revised_evidence": row["revised_evidence"],
                    "human_evidence": row["human_evidence"],
                    "human_confidence": row["human_confidence"],
                    "human_notes": row["human_notes"],
                    "validated_evidence": row["validated_evidence"],
                    "label_source": row["label_source"],
                    "agrees_with_original": "" if not row["human_evidence"] else int(row["human_evidence"] == row["original_evidence"]),
                    "agrees_with_revised": "" if not row["human_evidence"] else int(row["human_evidence"] == row["revised_evidence"]),
                    "binary_label": "" if binary is None else binary,
                }
            )

    dump_json(OUT / "phase3b_human_validation_metrics.json", payload)
    print("reviewed", len(human_rows))
    print("agree revised", payload["agreement_versus_revised"]["n_agree"], payload["agreement_versus_revised"]["cohens_kappa"])
    print("agree original", payload["agreement_versus_original"]["n_agree"], payload["agreement_versus_original"]["cohens_kappa"])
    print("cal S1", metrics["calibration"]["S1"]["auroc"], metrics["calibration"]["S1"]["brier"])
    print("dev S1", metrics["development"]["S1"]["auroc"], metrics["development"]["S1"]["brier"], metrics["development"]["S1"]["n"])
    print("eligible", metrics["n_calibration_eligible"], metrics["n_development_eligible"])
    print("changes", len(changed))


if __name__ == "__main__":
    main()
