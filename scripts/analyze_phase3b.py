"""Local Phase 3b audit queue, sufficiency models, and later recovery summary.

GPU trajectories are read from artifacts/phase3b when they exist. The held-out
split is never loaded.
"""

from __future__ import annotations

import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import dump_json
from src.phase3 import connected_group_ids, questions_linked_to
from src.phase3b import (
    MODEL_FEATURES,
    SEED,
    SUFFICIENCY_FEATURES,
    binary_sufficiency,
    cross_validate,
    fit_full,
    paired_brier_interval,
    score_probabilities,
    sufficiency_logit,
)

OUT = REPO_ROOT / "artifacts" / "phase3b"
PHASE3 = REPO_ROOT / "artifacts" / "phase3"
LABELS = {"sufficient", "insufficient", "ambiguous"}


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def _annotations() -> list[dict]:
    with (PHASE3 / "phase3_annotations.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def hop1_records() -> list[dict]:
    """One first-hop record per calibration or development question."""
    labels = {
        (row["dataset"], row["question_id"]): row
        for row in _annotations()
        if row["dataset"] in {"calibration", "development"} and row["prompt_version"] == "reader_v2_best_effort"
    }
    records = []
    seen = set()
    for row in _read_jsonl(PHASE3 / "phase3_predictions.jsonl"):
        if row.get("stage") not in {"calibration", "development"}:
            continue
        if row.get("prompt_version") != "reader_v2_best_effort":
            continue
        key = (row["stage"], row["question_id"])
        if key in seen or key not in labels:
            continue
        seen.add(key)
        hop = row["hops"][0]
        suff = hop["evidence_sufficiency"]
        preview = hop["features_preview"]
        label = labels[key]
        records.append(
            {
                "dataset": row["stage"],
                "question_id": row["question_id"],
                "hop": 1,
                "subquestion": hop["question"],
                "passages": hop["retrieved"],
                "original_evidence": label["evidence_sufficiency"],
                "evidence_justification": label["evidence_justification"],
                "semantic_correctness": label["semantic_correctness"],
                "grounding": label["grounding"],
                "bridge_suitability": label["bridge_suitability"],
                "reference_answer_quality": label["reference_answer_quality"],
                "question_quality": label["question_quality"],
                "prediction": label["prediction"],
                "gold_answer": label["gold_answer"],
                "answer_justification": label["answer_justification"],
                "support_recall_at_3": row["evaluation"]["hop1_support_recall_at_3"],
                "hop1_exact_match": row["evaluation"]["hop1_exact_match"],
                "hop1_token_f1": row["evaluation"]["hop1_token_f1"],
                "final_exact_match": row["evaluation"]["final_exact_match"],
                "final_token_f1": row["evaluation"]["final_token_f1"],
                "hop2_attempted": row["evaluation"]["hop2_attempted"],
                "sufficiency_logit": sufficiency_logit(suff["yes_logprob"], suff["no_logprob"]),
                "raw_sufficiency_score": float(suff["score"]),
                "dense_max_score": float(preview["dense_max_score"]),
                "dense_score_margin": float(preview["dense_score_margin"]),
                "retriever_agreement": float(preview["retriever_agreement"]),
                "question_token_recall": float(preview["question_token_recall"]),
            }
        )
    return records


def review_queue(records: list[dict]) -> list[dict]:
    rng = np.random.default_rng(SEED)
    insufficient = [row for row in records if row["original_evidence"] == "insufficient"]
    ambiguous = [row for row in records if row["original_evidence"] == "ambiguous"]
    sufficient = [row for row in records if row["original_evidence"] == "sufficient"]
    order = np.argsort([row["question_id"] for row in sufficient])
    sufficient = [sufficient[index] for index in order]
    take = rng.choice(len(sufficient), size=20, replace=False)
    sampled = [sufficient[index] for index in sorted(take.tolist())]
    queue = []
    for reason, rows in (("insufficient", insufficient), ("ambiguous", ambiguous), ("sufficient_sample", sampled)):
        for row in sorted(rows, key=lambda item: (item["dataset"], item["question_id"])):
            queue.append({**row, "review_reason": reason, "review_track": "evidence"})
    errors = [row for row in records if row["semantic_correctness"] == "incorrect"]
    for row in sorted(errors, key=lambda item: (item["dataset"], item["question_id"])):
        queue.append({**row, "review_reason": "semantic_error", "review_track": "semantic_error"})
    return queue


def write_review(queue: list[dict]) -> None:
    fields = [
        "review_track",
        "review_reason",
        "dataset",
        "question_id",
        "subquestion",
        "passage_1_title",
        "passage_1_text",
        "passage_2_title",
        "passage_2_text",
        "passage_3_title",
        "passage_3_text",
        "prediction",
        "gold_answer",
        "original_semantic_label",
        "reviewer_label",
        "reviewer_notes",
    ]
    path = OUT / "phase3b_annotation_review.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in queue:
            passages = row["passages"]
            blinded = row["review_track"] == "evidence"
            item = {
                "review_track": row["review_track"],
                "review_reason": row["review_reason"],
                "dataset": row["dataset"],
                "question_id": row["question_id"],
                "subquestion": row["subquestion"],
                "reviewer_label": "",
                "reviewer_notes": "",
            }
            for index in range(3):
                passage = passages[index] if index < len(passages) else {}
                item[f"passage_{index + 1}_title"] = passage.get("title", "")
                item[f"passage_{index + 1}_text"] = passage.get("text", "")
            if blinded:
                item["prediction"] = ""
                item["gold_answer"] = ""
                item["original_semantic_label"] = ""
            else:
                item["prediction"] = row["prediction"]
                item["gold_answer"] = row["gold_answer"]
                item["original_semantic_label"] = row["semantic_correctness"]
            writer.writerow(item)


def _matrix(rows: list[dict]) -> np.ndarray:
    return np.column_stack([np.asarray([row[name] for row in rows], dtype=float) for name in SUFFICIENCY_FEATURES])


def _eligible(records: list[dict], label_key: str) -> list[dict]:
    return [row for row in records if binary_sufficiency(row[label_key]) is not None]


def fit_models(records: list[dict], label_key: str) -> dict:
    calibration = [row for row in records if row["dataset"] == "calibration"]
    development = [row for row in records if row["dataset"] == "development"]
    groups = connected_group_ids([row["question_id"] for row in calibration])
    linked = set(questions_linked_to([row["question_id"] for row in calibration], [row["question_id"] for row in development]))
    eligible = _eligible(calibration, label_key)
    y = np.asarray([binary_sufficiency(row[label_key]) for row in eligible])
    x = _matrix(eligible)
    group_labels = [groups[row["question_id"]] for row in eligible]
    models = {}
    for name, features in MODEL_FEATURES.items():
        columns = [SUFFICIENCY_FEATURES.index(feature) for feature in features]
        result = cross_validate(x[:, columns], y, group_labels, features)
        models[name] = result
    raw = np.asarray([row["raw_sufficiency_score"] for row in eligible])
    dev = _eligible(development, label_key)
    dev_y = np.asarray([binary_sufficiency(row[label_key]) for row in dev])
    dev_x = _matrix(dev)
    dev_predictions = {}
    specs = {}
    for name, features in MODEL_FEATURES.items():
        columns = [SUFFICIENCY_FEATURES.index(feature) for feature in features]
        probability, spec = fit_full(x[:, columns], y, dev_x[:, columns])
        specs[name] = spec
        dev_predictions[name] = probability
    unlinked = [row for row in eligible if row["question_id"] not in linked]
    sensitivity = {}
    if unlinked:
        y_u = np.asarray([binary_sufficiency(row[label_key]) for row in unlinked])
        x_u = _matrix(unlinked)
        for name in ("S1", "S3"):
            columns = [SUFFICIENCY_FEATURES.index(feature) for feature in MODEL_FEATURES[name]]
            if len(np.unique(y_u)) < 2:
                continue
            probability, spec = fit_full(x_u[:, columns], y_u, dev_x[:, columns])
            sensitivity[name] = {
                "n_unlinked_calibration": len(unlinked),
                "n_linked_excluded": len(eligible) - len(unlinked),
                "development": score_probabilities(dev_y, probability, np.full(len(dev_y), float(y_u.mean()))),
                "coefficients": spec["coefficients"],
                "intercept": spec["intercept"],
            }
    return {
        "groups": groups,
        "linked": linked,
        "eligible": eligible,
        "y": y,
        "models": models,
        "raw": raw,
        "development": dev,
        "dev_y": dev_y,
        "dev_predictions": dev_predictions,
        "specs": specs,
        "sensitivity": sensitivity,
        "s0_development": float(y.mean()),
    }


def _clean(value):
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items() if key not in {"oof", "s0", "fold_ids"}}
    if isinstance(value, list):
        return [_clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def summarize(fitted: dict) -> dict:
    y = fitted["y"]
    summary = {"calibration": {}, "development": {}}
    raw_scores = score_probabilities(y, fitted["raw"], fitted["models"]["S1"]["s0"])
    summary["calibration"]["Raw"] = raw_scores
    summary["calibration"]["Raw"]["note"] = "Unfitted score. The AUROC is not an out-of-fold estimate."
    for name, result in fitted["models"].items():
        summary["calibration"][name] = score_probabilities(y, result["oof"], result["s0"])
        summary["calibration"][name]["pooled_auroc"] = result["pooled_auroc"]
        summary["calibration"][name]["weighted_within_fold_auroc"] = result["weighted_within_fold_auroc"]
        summary["calibration"][name]["folds"] = result["folds"]
    dev_y = fitted["dev_y"]
    constant = np.full(len(dev_y), fitted["s0_development"])
    summary["development"]["S0"] = score_probabilities(dev_y, constant, constant)
    summary["development"]["Raw"] = score_probabilities(dev_y, np.asarray([row["raw_sufficiency_score"] for row in fitted["development"]]), constant)
    for name, probability in fitted["dev_predictions"].items():
        summary["development"][name] = score_probabilities(dev_y, probability, constant)
        summary["development"][name]["coefficients"] = fitted["specs"][name]["coefficients"]
        summary["development"][name]["intercept"] = fitted["specs"][name]["intercept"]
    s0 = fitted["models"]["S1"]["s0"]
    groups = [fitted["groups"][row["question_id"]] for row in fitted["eligible"]]
    comparisons = {}
    for name in ("Raw", "S1", "S2", "S3"):
        left = s0
        right = fitted["raw"] if name == "Raw" else fitted["models"][name]["oof"]
        comparisons[name] = paired_brier_interval(y, left, right, groups)
    summary["calibration_brier_difference_vs_s0"] = comparisons
    summary["sensitivity_excluding_development_links"] = fitted["sensitivity"]
    summary["n_calibration_eligible"] = len(fitted["eligible"])
    summary["n_development_eligible"] = len(fitted["development"])
    summary["ambiguous_calibration"] = sum(1 for row in fitted["eligible"] if False)
    return _clean(summary)


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    records = hop1_records()
    queue = review_queue(records)
    write_review(queue)
    counts = {}
    for row in records:
        counts[row["original_evidence"]] = counts.get(row["original_evidence"], 0) + 1
    for row in records:
        row["label"] = row["original_evidence"]
    fitted = fit_models(records, "label")
    dump_json(
        OUT / "_reproduction_original_labels.json",
        {
            "label_counts": counts,
            "review_rows": len(queue),
            "evidence_review_rows": sum(1 for row in queue if row["review_track"] == "evidence"),
            "semantic_error_rows": sum(1 for row in queue if row["review_track"] == "semantic_error"),
            "metrics": summarize(fitted),
        },
    )
    print("records", len(records), "review", len(queue), "counts", counts)


if __name__ == "__main__":
    main()
