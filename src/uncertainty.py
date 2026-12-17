"""Planned uncertainty estimators.

U0 is the calibration-set prevalence. U1–U4 are feature groups. U5 is the
combined regularized logistic regression. None of these are fit on the pilot.
The pilot split is for diagnosing the reader, not for selecting a threshold.
"""

from __future__ import annotations

ESTIMATORS = {
    "U0": "constant probability equal to calibration-set correctness prevalence",
    "U1": "retrieval relevance features",
    "U2": "generation confidence features",
    "U3": "answer-evidence lexical and semantic features",
    "U4": "natural language inference features",
    "U5": "combined features",
}

FEATURE_GROUPS = {
    "U1": ["bm25_max", "bm25_mean_retrieved", "bm25_margin", "dense_max", "dense_mean_retrieved", "dense_margin", "question_token_recall_max"],
    "U2": ["mean_answer_logprob", "min_answer_logprob", "generated_tokens"],
    "U3": ["answer_in_retrieved", "answer_passage_jaccard_max"],
    "U4": ["nli_entailment_max", "nli_contradiction_max", "nli_neutral_at_best_support"],
}


class EstimatorNotFit(RuntimeError):
    pass


def fit_estimator(*_args, **_kwargs):
    raise EstimatorNotFit(
        "Uncertainty estimators are not fit during the pilot. "
        "Use the calibration split only after the pilot review, and do not use the held-out evaluation split."
    )
