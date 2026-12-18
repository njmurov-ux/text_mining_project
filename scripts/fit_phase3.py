"""Fit the Phase 3 logistic uncertainty estimators on provisional labels.

The fit is exploratory until the researcher reviews the annotations. Gold
answers, support flags, and downstream correctness are not model inputs.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.phase3 import PREDEFINED_LOGISTIC_C, clip_probability, connected_group_ids, grouped_resample_indices, questions_linked_to

OUT = ROOT / "artifacts" / "phase3"
SEED = 20261217
DRAWS = 5000
MAX_ITER = 1000
COMPACT_C = 0.1

U5_FEATURES = [
    "generation_min_logprob",
    "dense_max_score",
    "dense_score_margin",
    "retriever_agreement",
    "answer_occurrence",
    "question_token_recall",
    "evidence_sufficiency_score",
]
U5_MEAN_FEATURES = ["generation_mean_logprob", *U5_FEATURES[1:]]
COMPACT_FEATURES = ["generation_min_logprob", "dense_max_score", "evidence_sufficiency_score"]
ESTIMATORS = {
    "U1": ["generation_min_logprob"],
    "U2": ["dense_max_score", "dense_score_margin", "retriever_agreement"],
    "U3": ["answer_occurrence", "question_token_recall", "evidence_sufficiency_score"],
    "U4": ["evidence_sufficiency_score"],
    "U5": U5_FEATURES,
    "U5_mean_sensitivity": U5_MEAN_FEATURES,
    "U5_compact": COMPACT_FEATURES,
}
CLIPPED = {"evidence_sufficiency_score"}


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _float(value: str) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def eligible(rows: list[dict]) -> tuple[list[dict], dict]:
    """Keep non-abstaining answers with a definite semantic label."""
    kept = []
    counts = {"correct": 0, "incorrect": 0, "uncertain_excluded": 0, "abstention_excluded": 0, "other_excluded": 0}
    for row in rows:
        label = row["semantic_correctness"]
        if label == "abstention":
            counts["abstention_excluded"] += 1
        elif label == "uncertain":
            counts["uncertain_excluded"] += 1
        elif label == "correct":
            counts["correct"] += 1
            kept.append(row)
        elif label == "incorrect":
            counts["incorrect"] += 1
            kept.append(row)
        else:
            counts["other_excluded"] += 1
    return kept, counts


def _matrix(rows: list[dict], features: list[str]) -> tuple[np.ndarray, np.ndarray]:
    usable = []
    for row in rows:
        values = []
        missing = False
        for name in features:
            value = _float(row.get(name))
            if value is None or not np.isfinite(value):
                missing = True
                break
            if name in CLIPPED:
                value = clip_probability(value)
            values.append(value)
        if not missing:
            usable.append((values, 1 if row["semantic_correctness"] == "correct" else 0, row))
    if not usable:
        return np.empty((0, len(features))), np.empty(0, dtype=int), []
    x = np.asarray([item[0] for item in usable], dtype=float)
    y = np.asarray([item[1] for item in usable], dtype=int)
    kept = [item[2] for item in usable]
    return x, y, kept


def _fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_apply: np.ndarray, regularization: float) -> tuple[np.ndarray, dict]:
    scaler = StandardScaler()
    train = scaler.fit_transform(x_train)
    applied = scaler.transform(x_apply)
    model = LogisticRegression(C=regularization, solver="lbfgs", max_iter=MAX_ITER)
    model.fit(train, y_train)
    probability = model.predict_proba(applied)[:, 1]
    iterations = int(np.max(model.n_iter_))
    return probability, {
        "C": regularization,
        "solver": "lbfgs",
        "max_iter": MAX_ITER,
        "n_iter": iterations,
        "converged": iterations < MAX_ITER,
        "intercept": float(model.intercept_[0]),
        "coefficients": [float(value) for value in model.coef_.ravel()],
        "scaler_mean": [float(value) for value in scaler.mean_],
        "scaler_scale": [float(value) for value in scaler.scale_],
    }


def _folds(question_ids: list[str], n_splits: int = 5) -> list[np.ndarray]:
    groups = connected_group_ids(question_ids)
    labels = [groups[question_id] for question_id in question_ids]
    unique = sorted(set(labels))
    if len(unique) < 2:
        return []
    splits = min(n_splits, len(unique))
    buckets: list[list[int]] = [[] for _ in range(splits)]
    # Assign whole groups round-robin after shuffling with the fixed seed.
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(unique))
    for position, index in enumerate(order):
        group = unique[int(index)]
        members = [row for row, label in enumerate(labels) if label == group]
        buckets[position % splits].extend(members)
    return [np.asarray(sorted(bucket), dtype=int) for bucket in buckets if bucket]


def _oof(x: np.ndarray, y: np.ndarray, question_ids: list[str], regularization: float) -> tuple[np.ndarray, list[dict]]:
    folds = _folds(question_ids)
    oof = np.full(len(y), np.nan)
    details = []
    for fold_id, test_index in enumerate(folds):
        train_mask = np.ones(len(y), dtype=bool)
        train_mask[test_index] = False
        if len(np.unique(y[train_mask])) < 2:
            details.append({"fold": fold_id, "status": "one_class_training_fold"})
            continue
        probability, spec = _fit_predict(x[train_mask], y[train_mask], x[test_index], regularization)
        oof[test_index] = probability
        details.append({"fold": fold_id, "n_test": int(len(test_index)), "status": "fit", **{k: spec[k] for k in ("n_iter", "converged")}})
    return oof, details


def _scores(y: np.ndarray, p: np.ndarray) -> dict:
    mask = np.isfinite(p)
    y = y[mask]
    p = np.clip(p[mask], 1e-6, 1 - 1e-6)
    result = {"n": int(len(y)), "n_positive": int(y.sum()) if len(y) else 0, "n_negative": int((1 - y).sum()) if len(y) else 0}
    if len(y) == 0:
        return result
    result["prevalence"] = float(y.mean())
    result["brier"] = float(brier_score_loss(y, p))
    result["log_loss"] = float(log_loss(y, p, labels=[0, 1]))
    if result["n_positive"] >= 1 and result["n_negative"] >= 1:
        result["auroc"] = float(roc_auc_score(y, p))
        result["average_precision"] = float(average_precision_score(y, p))
    else:
        result["auroc"] = None
        result["average_precision"] = None
    return result


def _bootstrap(y: np.ndarray, left: np.ndarray, right: np.ndarray, groups: list[str]) -> dict:
    rng = np.random.default_rng(SEED)
    brier = []
    auroc = []
    excluded = 0
    for _ in range(DRAWS):
        take = grouped_resample_indices(groups, rng)
        y_s, l_s, r_s = y[take], left[take], right[take]
        brier.append(float(brier_score_loss(y_s, r_s) - brier_score_loss(y_s, l_s)))
        if len(np.unique(y_s)) < 2:
            excluded += 1
            continue
        auroc.append(float(roc_auc_score(y_s, r_s) - roc_auc_score(y_s, l_s)))
    def ci(values: list[float]) -> list[float] | None:
        if not values:
            return None
        lo, hi = np.quantile(np.asarray(values), [0.025, 0.975])
        return [float(lo), float(hi)]
    return {
        "draws": DRAWS,
        "seed": SEED,
        "brier_difference_mean": float(np.mean(brier)) if brier else None,
        "brier_difference_ci95": ci(brier),
        "auroc_difference_mean": float(np.mean(auroc)) if auroc else None,
        "auroc_difference_ci95": ci(auroc),
        "auroc_one_class_draws_excluded": excluded,
    }


def _reliability(y: np.ndarray, p: np.ndarray, bins: int = 5) -> list[dict]:
    mask = np.isfinite(p)
    y, p = y[mask], p[mask]
    if len(y) < bins:
        bins = max(1, len(y) // 10)
    if bins < 2:
        return []
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    points = []
    for left, right in zip(edges[:-1], edges[1:]):
        chosen = (p > left) & (p <= right) if np.isfinite(left) else (p <= right)
        if int(chosen.sum()) == 0:
            continue
        points.append(
            {
                "n": int(chosen.sum()),
                "mean_predicted": float(p[chosen].mean()),
                "observed_frequency": float(y[chosen].mean()),
            }
        )
    return points


def _risk_coverage(y: np.ndarray, p: np.ndarray) -> list[dict]:
    mask = np.isfinite(p)
    y, p = y[mask], p[mask]
    order = np.argsort(-p)
    y = y[order]
    rows = []
    incorrect = np.cumsum(1 - y)
    for k in range(1, len(y) + 1):
        rows.append({"coverage": k / len(y), "n_retained": k, "error_rate": float(incorrect[k - 1] / k)})
    return rows


def main() -> None:
    features = _rows(OUT / "phase3_features.csv")
    by_split = {"calibration": [], "development": []}
    for row in features:
        if row["dataset"] in by_split:
            by_split[row["dataset"]].append(row)
    calibration, calibration_counts = eligible(by_split["calibration"])
    development, development_counts = eligible(by_split["development"])
    minority = min(calibration_counts["correct"], calibration_counts["incorrect"])
    status = {
        "calibration_counts": calibration_counts,
        "development_counts": development_counts,
        "minority_class_calibration": minority,
        "exploratory": True,
        "annotation_status": "provisional_coding_agent",
    }
    if minority < 10:
        status["fit_status"] = "insufficient_data"
        status["reason"] = "Fewer than 10 definite minority-class calibration answers. No multivariate classifier was fit."
        (OUT / "phase3_model_spec.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        with (OUT / "phase3_classifier_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["status"])
            writer.writeheader()
            writer.writerow({"status": "insufficient_data"})
        print(json.dumps(status, indent=2))
        return
    if minority < 30:
        status["fit_status"] = "compact"
        status["reason"] = (
            "The calibration minority class is between 10 and 29. "
            "Each fitted model uses at most three features. "
            "U5 is the predefined compact model, not the seven-feature model."
        )
        status["regularization_C"] = COMPACT_C
        active = {
            "U1": ESTIMATORS["U1"],
            "U2": ESTIMATORS["U2"],
            "U3": ESTIMATORS["U3"],
            "U4": ESTIMATORS["U4"],
            "U5": COMPACT_FEATURES,
        }
    else:
        status["fit_status"] = "full"
        status["reason"] = "Minority class is at least 30. The predefined seven-feature model is fit, with the stated caution."
        status["regularization_C"] = PREDEFINED_LOGISTIC_C
        active = {name: ESTIMATORS[name] for name in ("U1", "U2", "U3", "U4", "U5", "U5_mean_sensitivity")}
    regularization = float(status["regularization_C"])
    # Build aligned matrices per estimator. U0 uses the U5 row set so comparisons share a denominator.
    reference_features = active.get("U5", U5_FEATURES)
    x_cal, y_cal, cal_rows = _matrix(calibration, reference_features)
    x_dev, y_dev, dev_rows = _matrix(development, reference_features)
    if len(np.unique(y_cal)) < 2:
        status["fit_status"] = "insufficient_data"
        status["reason"] = "The calibration rows with complete features contain only one class."
        (OUT / "phase3_model_spec.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        return
    prevalence = float(y_cal.mean())
    predictions = {"U0": {"calibration_oof": np.full(len(y_cal), prevalence), "development": np.full(len(y_dev), prevalence), "spec": {"type": "constant", "prevalence": prevalence}}}
    specs = {"U0": predictions["U0"]["spec"]}
    for name, columns in active.items():
        # Re-extract so a feature-specific missing value does not silently reuse another matrix.
        x_name, y_name, rows_name = _matrix(calibration, columns)
        if [row["question_id"] for row in rows_name] != [row["question_id"] for row in cal_rows]:
            raise SystemExit(f"{name} dropped a different set of calibration rows than the reference model.")
        oof, fold_details = _oof(x_name, y_name, [row["question_id"] for row in rows_name], regularization)
        x_apply, y_apply, rows_apply = _matrix(development, columns)
        if [row["question_id"] for row in rows_apply] != [row["question_id"] for row in dev_rows]:
            raise SystemExit(f"{name} dropped a different set of development rows than the reference model.")
        probability, spec = _fit_predict(x_name, y_name, x_apply, regularization)
        spec.update({"features": columns, "folds": fold_details, "class_weight": None})
        specs[name] = spec
        predictions[name] = {"calibration_oof": oof, "development": probability}
    metrics = {}
    for name in list(predictions):
        metrics[name] = {
            "calibration_oof": _scores(y_cal, predictions[name]["calibration_oof"]),
            "development": _scores(y_dev, predictions[name]["development"]),
        }
    groups_cal = [connected_group_ids([row["question_id"] for row in cal_rows])[row["question_id"]] for row in cal_rows]
    groups_dev = [connected_group_ids([row["question_id"] for row in dev_rows])[row["question_id"]] for row in dev_rows]
    comparisons = {}
    if "U5" in predictions:
        for other in [name for name in predictions if name != "U5"]:
            comparisons[f"U5_minus_{other}"] = {
                "calibration_oof": _bootstrap(y_cal, predictions[other]["calibration_oof"], predictions["U5"]["calibration_oof"], groups_cal),
                "development": _bootstrap(y_dev, predictions[other]["development"], predictions["U5"]["development"], groups_dev),
            }
    linked = set(questions_linked_to([row["question_id"] for row in cal_rows], [row["question_id"] for row in dev_rows]))
    unlinked = np.asarray([row["question_id"] not in linked for row in cal_rows])
    sensitivity = {"n_linked_calibration_rows": int((~unlinked).sum()), "n_unlinked": int(unlinked.sum())}
    if unlinked.any() and "U5" in predictions:
        sensitivity["U5_oof_unlinked"] = _scores(y_cal[unlinked], predictions["U5"]["calibration_oof"][unlinked])
        sensitivity["U0_oof_unlinked"] = _scores(y_cal[unlinked], predictions["U0"]["calibration_oof"][unlinked])
    status["metrics"] = metrics
    status["comparisons_u5_minus_other"] = comparisons
    status["development_link_sensitivity"] = sensitivity
    status["model_spec"] = {name: {key: value for key, value in spec.items() if key != "folds"} | {"folds": spec.get("folds", [])} for name, spec in specs.items()}
    (OUT / "phase3_model_spec.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    with (OUT / "phase3_classifier_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = ["dataset", "question_id", "estimator", "probability", "semantic_label", "prediction_role"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for name, payload in predictions.items():
            for row, probability in zip(cal_rows, payload["calibration_oof"]):
                writer.writerow({"dataset": "calibration", "question_id": row["question_id"], "estimator": name, "probability": "" if not np.isfinite(probability) else f"{probability:.6f}", "semantic_label": row["semantic_correctness"], "prediction_role": "out_of_fold"})
            for row, probability in zip(dev_rows, payload["development"]):
                writer.writerow({"dataset": "development", "question_id": row["question_id"], "estimator": name, "probability": f"{probability:.6f}", "semantic_label": row["semantic_correctness"], "prediction_role": "fit_on_calibration"})
    if "U5" in predictions and np.isfinite(predictions["U5"]["calibration_oof"]).any():
        _figures(y_cal, y_dev, predictions, metrics)
    print(json.dumps({"fit_status": status["fit_status"], "minority": minority, "metrics": {name: metrics[name] for name in metrics}}, indent=2))


def _figures(y_cal: np.ndarray, y_dev: np.ndarray, predictions: dict, metrics: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = [name for name in ("U0", "U1", "U2", "U3", "U4", "U5") if name in metrics and metrics[name]["calibration_oof"].get("auroc") is not None]
    if order:
        figure, axis = plt.subplots(figsize=(7.2, 4.2))
        xpos = np.arange(len(order))
        width = 0.36
        axis.bar(xpos - width / 2, [metrics[name]["calibration_oof"]["auroc"] for name in order], width, label="Calibration out of fold")
        axis.bar(xpos + width / 2, [metrics[name]["development"]["auroc"] or 0 for name in order], width, label="Development")
        axis.set_xticks(xpos, order)
        axis.set_ylim(0.0, 1.0)
        axis.set_ylabel("AUROC")
        axis.set_title("Feature-group discrimination")
        axis.legend(frameon=False)
        figure.tight_layout()
        figure.savefig(OUT / "phase3_feature_ablation.png", dpi=160)
        plt.close(figure)
    reliability = _reliability(y_cal, predictions["U5"]["calibration_oof"])
    if reliability:
        figure, axis = plt.subplots(figsize=(4.8, 4.6))
        axis.plot([0, 1], [0, 1], color="0.6", linewidth=1)
        axis.plot([point["mean_predicted"] for point in reliability], [point["observed_frequency"] for point in reliability], marker="o")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_xlabel("Mean predicted probability")
        axis.set_ylabel("Observed semantic correctness")
        axis.set_title("Calibration reliability")
        figure.tight_layout()
        figure.savefig(OUT / "phase3_calibration_curve.png", dpi=160)
        plt.close(figure)
    curve = _risk_coverage(y_cal, predictions["U5"]["calibration_oof"])
    if curve:
        figure, axis = plt.subplots(figsize=(5.4, 4.2))
        axis.plot([point["coverage"] for point in curve], [point["error_rate"] for point in curve])
        axis.set_xlabel("Coverage")
        axis.set_ylabel("Intermediate-answer error rate")
        axis.set_title("Risk-coverage, diagnostic only")
        figure.tight_layout()
        figure.savefig(OUT / "phase3_risk_coverage.png", dpi=160)
        plt.close(figure)
    (OUT / "_reliability_points.json").write_text(json.dumps({"reliability": reliability}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
