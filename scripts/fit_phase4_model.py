"""Freeze the human-augmented S1 model and the hop-2 intercept adjustment."""

from __future__ import annotations

import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analyze_phase3b import fit_models, hop1_records, summarize
from src.common import dump_json
from src.phase4 import binary_log_loss, calibrated_probability, fit_hop2_intercept, s1_linear

OUT = REPO_ROOT / "artifacts" / "phase4"
PHASE3B = REPO_ROOT / "artifacts" / "phase3b"


def _validated_records() -> list[dict]:
    labels = {
        row["question_id"]: row["validated_evidence"]
        for row in csv.DictReader((PHASE3B / "phase3b_validated_annotations.csv").open(encoding="utf-8"))
    }
    records = hop1_records()
    for row in records:
        row["label"] = labels[row["question_id"]]
    return records


def _hop2_rows() -> list[dict]:
    labels = {}
    for row in csv.DictReader((PHASE3B / "phase3b_annotations.csv").open(encoding="utf-8")):
        if row["dataset"] == "development" and row["hop"] == "2":
            labels[row["question_id"]] = row["revised_evidence"] or row["original_evidence"]
    rows = []
    for line in (PHASE3B / "phase3b_baseline_predictions.jsonl").open(encoding="utf-8"):
        record = json.loads(line)
        if len(record["hops"]) < 2:
            continue
        hop = record["hops"][1]
        logit = float(hop["features_preview"]["sufficiency_logit"])
        rows.append(
            {
                "question_id": record["question_id"],
                "label": labels[record["question_id"]],
                "logit": logit,
                "raw_score": float(hop["evidence_sufficiency"]["score"]),
            }
        )
    return rows


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    records = _validated_records()
    fitted = fit_models(records, "label")
    summary = summarize(fitted)
    spec = fitted["specs"]["S1"]
    previous = json.loads((PHASE3B / "phase3b_human_validation_metrics.json").read_text(encoding="utf-8"))
    previous_fit = previous["s1_refit"]["development_fit"]
    previous_dev = previous["s1_refit"]["metrics"]["development"]["S1"]
    checks = {
        "coefficient": abs(spec["coefficients"][0] - previous_fit["coefficients"][0]),
        "intercept": abs(spec["intercept"] - previous_fit["intercept"]),
        "scaler_mean": abs(spec["scaler_mean"][0] - previous_fit["scaler_mean"][0]),
        "scaler_scale": abs(spec["scaler_scale"][0] - previous_fit["scaler_scale"][0]),
        "development_auroc": abs(summary["development"]["S1"]["auroc"] - previous_dev["auroc"]),
        "development_brier": abs(summary["development"]["S1"]["brier"] - previous_dev["brier"]),
    }
    if any(value > 1e-10 for value in checks.values()):
        raise SystemExit(f"S1 did not reproduce the human-validation fit: {checks}")

    hop2 = _hop2_rows()
    definite = [row for row in hop2 if row["label"] in {"sufficient", "insufficient"}]
    y = np.asarray([1 if row["label"] == "sufficient" else 0 for row in definite])
    linear = np.asarray([s1_linear(spec, row["logit"]) for row in definite])
    p_before = np.asarray([calibrated_probability(spec, row["logit"], 2, 0.0) for row in definite])
    delta = fit_hop2_intercept(y, linear)
    p_after = np.asarray([calibrated_probability(spec, row["logit"], 2, delta) for row in definite])
    auroc_before = float(roc_auc_score(y, p_before))
    auroc_after = float(roc_auc_score(y, p_after))
    if abs(auroc_before - auroc_after) > 1e-12:
        raise SystemExit("Hop-2 intercept adjustment changed AUROC.")

    all_before = [calibrated_probability(spec, row["logit"], 2, 0.0) for row in hop2]
    all_after = [calibrated_probability(spec, row["logit"], 2, delta) for row in hop2]
    hop2_report = {
        "n_attempted": len(hop2),
        "n_definite": len(definite),
        "n_sufficient": int(y.sum()),
        "n_insufficient": int(len(y) - y.sum()),
        "n_ambiguous": sum(row["label"] == "ambiguous" for row in hop2),
        "prevalence_sufficient": float(y.mean()),
        "delta": delta,
        "before": {
            "auroc": auroc_before,
            "brier": float(brier_score_loss(y, np.clip(p_before, 1e-6, 1 - 1e-6))),
            "log_loss": binary_log_loss(y, p_before),
            "mean_probability_definite": float(p_before.mean()),
            "mean_probability_attempted": float(np.mean(all_before)),
        },
        "after": {
            "auroc": auroc_after,
            "brier": float(brier_score_loss(y, np.clip(p_after, 1e-6, 1 - 1e-6))),
            "log_loss": binary_log_loss(y, p_after),
            "mean_probability_definite": float(p_after.mean()),
            "mean_probability_attempted": float(np.mean(all_after)),
        },
        "fit_split": "development",
        "independent_validation": False,
        "note": (
            "The intercept was estimated on the same definite second-hop development "
            "annotations used to report the after-adjustment scores. That improvement "
            "is not independent validation. The adjustment is monotonic, so AUROC is unchanged."
        ),
    }
    model_spec = {
        "model": "S1",
        "predictor": "z = yes_logprob - no_logprob",
        "probability": "sigmoid(intercept + coefficient * (z - scaler_mean) / scaler_scale)",
        "hop2_probability": "sigmoid(logit(p_hop1_map) + delta_2)",
        "labels": "human_augmented_calibration",
        "label_file": "artifacts/phase3b/phase3b_validated_annotations.csv",
        "regularization": {"penalty": "l2", "C": 0.1, "class_weight": None},
        "standardization": "calibration_eligible_only",
        "ambiguous_excluded_from_fit": True,
        "n_calibration_eligible": summary["n_calibration_eligible"],
        "n_development_eligible": summary["n_development_eligible"],
        "coefficients": spec["coefficients"],
        "intercept": spec["intercept"],
        "scaler_mean": spec["scaler_mean"],
        "scaler_scale": spec["scaler_scale"],
        "train_prevalence": spec["train_prevalence"],
        "hop2_delta": delta,
        "reproduction_abs_diff": checks,
        "development_hop1": summary["development"]["S1"],
        "calibration_hop1": {
            "auroc": summary["calibration"]["S1"]["auroc"],
            "brier": summary["calibration"]["S1"]["brier"],
            "weighted_within_fold_auroc": summary["calibration"]["S1"]["weighted_within_fold_auroc"],
            "n": summary["calibration"]["S1"]["n"],
        },
        "hop2_recalibration": hop2_report,
        "threshold": 0.5,
        "held_out_questions_executed": False,
    }
    dump_json(OUT / "phase4_model_spec.json", model_spec)
    print("reproduced", checks)
    print("delta", delta)
    print("hop2 before", hop2_report["before"])
    print("hop2 after", hop2_report["after"])
    print("prevalence", hop2_report["prevalence_sufficient"], "auroc", auroc_before)


if __name__ == "__main__":
    main()
