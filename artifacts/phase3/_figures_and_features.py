"""Feature diagnostics and the three Phase 3 figures. No refit."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path("artifacts/phase3")
FEATURES = [
    "generation_mean_logprob",
    "generation_min_logprob",
    "dense_max_score",
    "dense_score_margin",
    "retriever_agreement",
    "answer_occurrence",
    "question_token_recall",
    "evidence_sufficiency_score",
]


def load_features() -> list[dict]:
    with (ROOT / "phase3_features.csv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def num(row: dict, name: str) -> float:
    value = row.get(name)
    if value is None or value == "":
        return np.nan
    return float(value)


def discrimination(rows: list[dict], feature: str, positive) -> dict:
    y = []
    s = []
    for row in rows:
        if row["semantic_correctness"] in {"abstention", "uncertain"} and positive == "semantic":
            continue
        score = num(row, feature)
        if not np.isfinite(score):
            continue
        if positive == "semantic":
            if row["semantic_correctness"] not in {"correct", "incorrect"}:
                continue
            y.append(1 if row["semantic_correctness"] == "correct" else 0)
        else:
            y.append(int(float(row["exact_match"])))
        s.append(score)
    y_arr = np.asarray(y)
    s_arr = np.asarray(s)
    result = {"n": int(len(y_arr)), "n_positive": int(y_arr.sum()) if len(y_arr) else 0}
    if len(y_arr) and result["n_positive"] not in {0, len(y_arr)}:
        result["auroc"] = float(roc_auc_score(y_arr, s_arr))
        result["average_precision"] = float(average_precision_score(y_arr, s_arr))
        result["mean_positive"] = float(s_arr[y_arr == 1].mean())
        result["mean_negative"] = float(s_arr[y_arr == 0].mean())
    return result


def main() -> None:
    rows = [row for row in load_features() if row["dataset"] in {"calibration", "development"}]
    calibration = [row for row in rows if row["dataset"] == "calibration"]
    missing = {name: sum(not np.isfinite(num(row, name)) for row in calibration) for name in FEATURES}
    definite = [row for row in calibration if row["semantic_correctness"] in {"correct", "incorrect"}]
    matrix = np.column_stack([[num(row, name) for row in definite] for name in FEATURES])
    # Pairwise correlation on rows with no missing feature.
    complete = np.isfinite(matrix).all(axis=1)
    correlation = np.corrcoef(matrix[complete].T)
    corr = {
        left: {right: None if not np.isfinite(correlation[i, j]) else float(correlation[i, j]) for j, right in enumerate(FEATURES)}
        for i, left in enumerate(FEATURES)
    }
    per_feature = {
        name: {
            "semantic": discrimination(calibration, name, "semantic"),
            "exact_match": discrimination(calibration, name, "exact"),
        }
        for name in FEATURES
    }
    sufficiency_rows = [row for row in calibration if row["evidence_sufficiency"] in {"sufficient", "insufficient"}]
    y = np.asarray([1 if row["evidence_sufficiency"] == "sufficient" else 0 for row in sufficiency_rows])
    score = np.asarray([num(row, "evidence_sufficiency_score") for row in sufficiency_rows])
    keep = np.isfinite(score)
    secondary = {
        "n": int(keep.sum()),
        "n_sufficient": int(y[keep].sum()),
        "n_insufficient": int((1 - y[keep]).sum()),
        "auroc": float(roc_auc_score(y[keep], score[keep])) if len(np.unique(y[keep])) > 1 else None,
        "note": "Ambiguous evidence labels are excluded. This is not the primary target.",
    }
    summary = {
        "missing_calibration": missing,
        "n_complete_definite_calibration": int(complete.sum()),
        "correlation": corr,
        "mean_min_logprob_correlation": corr["generation_mean_logprob"]["generation_min_logprob"],
        "per_feature_calibration": per_feature,
        "sufficiency_score_versus_annotated_sufficiency": secondary,
    }
    (ROOT / "_feature_quality.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    spec = json.loads((ROOT / "phase3_model_spec.json").read_text(encoding="utf-8"))
    order = ["U0", "U1", "U2", "U3", "U4", "U5"]
    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    xpos = np.arange(len(order))
    width = 0.36
    axis.bar(xpos - width / 2, [spec["metrics"][name]["calibration_oof"]["auroc"] for name in order], width, label="Calibration out of fold")
    axis.bar(xpos + width / 2, [spec["metrics"][name]["development"]["auroc"] for name in order], width, label="Development")
    axis.axhline(0.5, color="0.5", linewidth=1)
    axis.set_xticks(xpos, order)
    axis.set_ylim(0, 1)
    axis.set_ylabel("AUROC")
    axis.set_title("Feature-group discrimination")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(ROOT / "phase3_feature_ablation.png", dpi=160)
    plt.close(figure)

    probs = []
    with (ROOT / "phase3_classifier_predictions.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["estimator"] == "U5" and row["dataset"] == "calibration" and row["prediction_role"] == "out_of_fold" and row["probability"]:
                probs.append((1 if row["semantic_label"] == "correct" else 0, float(row["probability"])))
    y_hat = np.asarray([item[0] for item in probs])
    p_hat = np.asarray([item[1] for item in probs])
    order_idx = np.argsort(p_hat)
    y_hat, p_hat = y_hat[order_idx], p_hat[order_idx]
    bins = 5
    edges = np.linspace(0, len(p_hat), bins + 1).astype(int)
    pred_means, obs, counts = [], [], []
    for left, right in zip(edges[:-1], edges[1:]):
        pred_means.append(float(p_hat[left:right].mean()))
        obs.append(float(y_hat[left:right].mean()))
        counts.append(int(right - left))
    figure, axis = plt.subplots(figsize=(4.8, 4.6))
    axis.plot([0, 1], [0, 1], color="0.6", linewidth=1)
    axis.plot(pred_means, obs, marker="o")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Mean predicted probability")
    axis.set_ylabel("Observed semantic correctness")
    axis.set_title("Calibration reliability")
    figure.tight_layout()
    figure.savefig(ROOT / "phase3_calibration_curve.png", dpi=160)
    plt.close(figure)

    rank = np.argsort(-p_hat)
    y_rank = y_hat[rank]
    coverage = np.arange(1, len(y_rank) + 1) / len(y_rank)
    error = np.cumsum(1 - y_rank) / np.arange(1, len(y_rank) + 1)
    figure, axis = plt.subplots(figsize=(5.4, 4.2))
    axis.plot(coverage, error)
    axis.set_xlabel("Coverage")
    axis.set_ylabel("Intermediate-answer error rate")
    axis.set_title("Risk-coverage, diagnostic only")
    figure.tight_layout()
    figure.savefig(ROOT / "phase3_risk_coverage.png", dpi=160)
    plt.close(figure)
    print("mean-min", summary["mean_min_logprob_correlation"])
    print("secondary", secondary)
    print("missing", missing)
    for name, block in per_feature.items():
        print(name, "sem", block["semantic"].get("auroc"), "em", block["exact_match"].get("auroc"))


if __name__ == "__main__":
    main()
