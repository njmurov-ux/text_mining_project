"""Phase 3b evidence-sufficiency models and bridge-answer checks.

Semantic-correctness models from Phase 3 stay untouched. These helpers estimate
whether the retrieved context is sufficient, and they stop unusable reader
outputs from becoming the next retrieval query.
"""

from __future__ import annotations

import re
from typing import Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from src.evaluation import is_abstention, normalize_answer

SUFFICIENCY_FEATURES = [
    "sufficiency_logit",
    "dense_max_score",
    "dense_score_margin",
    "retriever_agreement",
    "question_token_recall",
]
MODEL_FEATURES = {
    "S1": ["sufficiency_logit"],
    "S2": ["dense_max_score", "dense_score_margin", "retriever_agreement", "question_token_recall"],
    "S3": SUFFICIENCY_FEATURES,
}
LOGISTIC_C = 0.1
N_SPLITS = 5
SEED = 20261217

_EXACT_REFUSALS = {
    "unknown",
    "n/a",
    "na",
    "none",
    "not specified",
    "not available",
    "cannot be determined",
    "not stated",
}
_REFUSAL_PATTERNS = (
    re.compile(r"\b(passages?|evidence|texts?)\b.{0,80}\b(do not|does not|don't|cannot|can't)\b", re.I),
    re.compile(r"\b(cannot|can't|can not)\b.{0,50}\b(identified|determined|established|extracted)\b", re.I),
    re.compile(r"\bno valid\b", re.I),
    re.compile(r"\bnot clearly identified\b", re.I),
    re.compile(r"\bno answer can be extracted\b", re.I),
)


def sufficiency_logit(yes_logprob: float, no_logprob: float) -> float:
    """Difference of saved continuation log-probabilities. This is not a probability."""
    return float(yes_logprob) - float(no_logprob)


def is_prose_refusal(text: str | None) -> bool:
    """True for a recognizable refusal that is not necessarily the canonical string.

    Entity names that contain commas or the word "and" are not refusals.
    """
    raw = (text or "").strip()
    if not raw:
        return False
    if is_abstention(raw) or normalize_answer(raw) in _EXACT_REFUSALS:
        return True
    return any(pattern.search(raw) for pattern in _REFUSAL_PATTERNS)


def bridge_usability(parsed_answer: str | None, parse_ok: bool, truncated: bool = False) -> str:
    """Return abstention, malformed, or valid before a string is used as a bridge.

    Truncation, an empty string, and a multiline parse are malformed. A canonical
    abstention or a prose refusal is an abstention. Either state blocks substitution.
    """
    text = (parsed_answer or "").strip()
    if not text or not parse_ok or truncated:
        return "malformed"
    if is_abstention(text) or is_prose_refusal(text):
        return "abstention"
    return "valid"


def binary_sufficiency(label: str) -> int | None:
    if label == "sufficient":
        return 1
    if label == "insufficient":
        return 0
    return None


def assign_folds(labels: Sequence[int], groups: Sequence[str], n_splits: int = N_SPLITS, seed: int = SEED) -> np.ndarray:
    """Fold ids. Groups were formed before ambiguous rows were removed."""
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_ids = np.full(len(labels), -1, dtype=int)
    dummy = np.zeros((len(labels), 1))
    for fold, (_, test_index) in enumerate(splitter.split(dummy, np.asarray(labels), np.asarray(groups))):
        fold_ids[test_index] = fold
    if np.any(fold_ids < 0):
        raise RuntimeError("Stratified grouped split left a row without a fold.")
    return fold_ids


def _fit_logistic(x_train: np.ndarray, y_train: np.ndarray, x_apply: np.ndarray) -> tuple[np.ndarray, dict, StandardScaler]:
    scaler = StandardScaler()
    train = scaler.fit_transform(x_train)
    applied = scaler.transform(x_apply)
    try:
        model = LogisticRegression(alpha=1.0 / LOGISTIC_C, solver="lbfgs", max_iter=1000)
    except TypeError:
        model = LogisticRegression(C=LOGISTIC_C, solver="lbfgs", max_iter=1000)
    model.fit(train, y_train)
    probability = model.predict_proba(applied)[:, 1]
    spec = {
        "C": LOGISTIC_C,
        "intercept": float(model.intercept_[0]),
        "coefficients": [float(value) for value in model.coef_.ravel()],
        "converged": int(np.max(model.n_iter_)) < 1000,
        "n_iter": int(np.max(model.n_iter_)),
        "scaler_mean": [float(value) for value in scaler.mean_],
        "scaler_scale": [float(value) for value in scaler.scale_],
    }
    return probability, spec, scaler


def cross_validate(x: np.ndarray, y: np.ndarray, groups: Sequence[str], features: Sequence[str]) -> dict:
    """Out-of-fold probabilities. S0 prevalence is computed inside each training fold."""
    fold_ids = assign_folds(y, groups)
    oof = np.full(len(y), np.nan)
    constant = np.full(len(y), np.nan)
    folds = []
    for fold in range(int(fold_ids.max()) + 1):
        test = fold_ids == fold
        train = ~test
        if len(np.unique(y[train])) < 2:
            folds.append({"fold": fold, "status": "one_class_training_fold", "n_test": int(test.sum())})
            continue
        probability, spec, _scaler = _fit_logistic(x[train][:, : len(features)], y[train], x[test][:, : len(features)])
        oof[test] = probability
        prevalence = float(y[train].mean())
        constant[test] = prevalence
        n_pos = int(y[test].sum())
        n_neg = int(test.sum() - n_pos)
        entry = {
            "fold": fold,
            "status": "fit",
            "n_sufficient": n_pos,
            "n_insufficient": n_neg,
            "train_prevalence": prevalence,
            **spec,
        }
        if n_pos > 0 and n_neg > 0:
            entry["auroc"] = float(roc_auc_score(y[test], probability))
            entry["pair_weight"] = n_pos * n_neg
        else:
            entry["auroc"] = None
            entry["pair_weight"] = 0
        folds.append(entry)
    weights = [item["pair_weight"] for item in folds if item.get("auroc") is not None]
    values = [item["auroc"] for item in folds if item.get("auroc") is not None]
    weighted = float(np.dot(values, weights) / sum(weights)) if weights else None
    return {
        "oof": oof,
        "s0": constant,
        "fold_ids": fold_ids,
        "folds": folds,
        "pooled_auroc": _auroc(y, oof),
        "weighted_within_fold_auroc": weighted,
    }


def fit_full(x_train: np.ndarray, y_train: np.ndarray, x_apply: np.ndarray) -> tuple[np.ndarray, dict]:
    probability, spec, _scaler = _fit_logistic(x_train, y_train, x_apply)
    spec["train_prevalence"] = float(y_train.mean())
    spec["class_weight"] = None
    return probability, spec


def _finite(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = np.isfinite(p)
    return y[mask], np.clip(p[mask], 1e-6, 1 - 1e-6)


def _auroc(y: np.ndarray, p: np.ndarray) -> float | None:
    y, p = _finite(y, p)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, p))


def score_probabilities(y: np.ndarray, p: np.ndarray, baseline: np.ndarray | None = None) -> dict:
    """y is 1 for sufficient evidence. Average precision treats insufficient as the target."""
    mask = np.isfinite(p)
    y = np.asarray(y)[mask]
    rank_score = np.asarray(p, dtype=float)[mask]
    p = np.clip(rank_score, 1e-6, 1 - 1e-6)
    base = None if baseline is None else np.clip(np.asarray(baseline)[mask], 1e-6, 1 - 1e-6)
    result = {
        "n": int(len(y)),
        "n_sufficient": int(y.sum()) if len(y) else 0,
        "n_insufficient": int((1 - y).sum()) if len(y) else 0,
    }
    if len(y) == 0:
        return result
    result["prevalence_sufficient"] = float(y.mean())
    result["auroc"] = None if len(np.unique(y)) < 2 else float(roc_auc_score(y, rank_score))
    insufficient = 1 - y
    result["average_precision_insufficient"] = (
        float(average_precision_score(insufficient, -rank_score)) if len(np.unique(insufficient)) > 1 else None
    )
    result["brier"] = float(brier_score_loss(y, p))
    result["log_loss"] = float(log_loss(y, p, labels=[0, 1]))
    order = np.argsort(p)
    bottom = max(1, int(round(0.2 * len(y))))
    chosen = order[:bottom]
    found = int(insufficient[chosen].sum())
    result["lowest_quintile"] = {
        "n": int(bottom),
        "precision_insufficient": found / bottom,
        "recall_insufficient": found / int(insufficient.sum()) if insufficient.sum() else None,
    }
    if base is not None:
        base_brier = float(brier_score_loss(y, base))
        result["baseline_brier"] = base_brier
        result["brier_skill_vs_s0"] = None if base_brier == 0 else float(1 - result["brier"] / base_brier)
    return result


def paired_brier_interval(
    y: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    groups: Sequence[str],
    draws: int = 5000,
    seed: int = SEED,
) -> dict:
    """Bootstrap right minus left. Fixed predictions: this is evaluation uncertainty only."""
    from src.phase3 import grouped_resample_indices

    rng = np.random.default_rng(seed)
    brier = []
    auroc = []
    excluded = 0
    for _ in range(draws):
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
        "draws": draws,
        "seed": seed,
        "brier_difference_mean": float(np.mean(brier)) if brier else None,
        "brier_difference_ci95": ci(brier),
        "auroc_difference_mean": float(np.mean(auroc)) if auroc else None,
        "auroc_difference_ci95": ci(auroc),
        "auroc_one_class_draws_excluded": excluded,
        "interpretation": "Resampling fixed predictions quantifies evaluation uncertainty. It does not refit the model or redraw annotations.",
    }
