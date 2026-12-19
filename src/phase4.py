"""Frozen Phase 4 uncertainty scores and recovery-policy decisions.

S1 is the hop-1 logistic map. Hop 2 keeps that ranking and adds one intercept.
A policy chooses a cached trajectory from its own decisions. It does not mix
a hop-2 result from one first-hop answer with a different first-hop answer.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from src.phase3b import bridge_usability

THRESHOLD = 0.5
READER_V2_MARK = "If the answer cannot be established from the passages, return exactly: insufficient evidence"


def sigmoid(value: float) -> float:
    value = float(value)
    if value >= 0:
        return float(1.0 / (1.0 + np.exp(-value)))
    exp_value = float(np.exp(value))
    return exp_value / (1.0 + exp_value)


def s1_linear(spec: Mapping, logit: float) -> float:
    """Calibration-set linear predictor. Standardization uses the frozen calibration moments."""
    mean = float(spec["scaler_mean"][0] if isinstance(spec["scaler_mean"], list) else spec["scaler_mean"])
    scale = float(spec["scaler_scale"][0] if isinstance(spec["scaler_scale"], list) else spec["scaler_scale"])
    coefficient = float(spec["coefficients"][0] if isinstance(spec["coefficients"], list) else spec["coefficient"])
    return float(spec["intercept"]) + coefficient * ((float(logit) - mean) / scale)


def calibrated_probability(spec: Mapping, logit: float, hop: int, hop2_delta: float = 0.0) -> float:
    linear = s1_linear(spec, logit)
    if hop == 2:
        linear += float(hop2_delta)
    elif hop != 1:
        raise ValueError(f"Unsupported hop {hop}")
    return sigmoid(linear)


def intervene(probability: float, threshold: float = THRESHOLD) -> bool:
    return float(probability) < float(threshold)


def fit_hop2_intercept(labels: np.ndarray, linear_predictors: np.ndarray, steps: int = 50) -> float:
    """Intercept that minimizes binary log loss. The S1 slope stays fixed."""
    y = np.asarray(labels, dtype=float)
    offset = np.asarray(linear_predictors, dtype=float)
    if len(y) == 0 or len(np.unique(y)) < 2:
        raise ValueError("Hop-2 recalibration needs both definite classes.")
    delta = 0.0
    for _ in range(steps):
        probability = 1.0 / (1.0 + np.exp(-(offset + delta)))
        gradient = float(np.sum(probability - y))
        hessian = float(np.sum(probability * (1.0 - probability)))
        if hessian <= 0:
            break
        delta -= gradient / hessian
    return float(delta)


def binary_log_loss(labels: np.ndarray, probability: np.ndarray) -> float:
    y = np.asarray(labels, dtype=float)
    p = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def final_output_state(generation: Mapping | None) -> str:
    """Abstention, malformed, or valid for the answer that ends the trajectory."""
    if not generation:
        return "malformed"
    return bridge_usability(
        generation.get("parsed_answer"),
        bool(generation.get("parse_ok")),
        bool(generation.get("truncated")),
    )


def corrected_prompt_version(generation: Mapping) -> str:
    """Return reader_v2 when the rendered prompt is the conservative reader prompt.

    Older traces stored the dataclass default reader_v1 even though reader_v2
    was the prompt that was actually rendered.
    """
    prompt = generation.get("prompt_text") or ""
    if READER_V2_MARK in prompt:
        return "reader_v2"
    extra = generation.get("extra") or {}
    return str(generation.get("prompt_version") or extra.get("prompt_version") or "")


def choose_trajectory(intervene_hop1: bool, intervene_hop2: bool, trajectories: Mapping[str, Mapping]) -> str:
    """Map hop decisions onto R00, R10, R01, or R11.

    Hop-2 recovery is ignored when the chosen first hop does not produce a valid bridge.
    """
    first = "R10" if intervene_hop1 else "R00"
    reached = len(trajectories[first]["hops"]) > 1 and not trajectories[first].get("terminated")
    if not reached or not intervene_hop2:
        return first
    return "R11" if intervene_hop1 else "R01"


def hop2_ordinary_logit(trajectory: Mapping) -> float | None:
    if len(trajectory.get("hops") or []) < 2:
        return None
    hop = trajectory["hops"][1]
    features = hop.get("features_preview") or {}
    if "sufficiency_logit" in features:
        return float(features["sufficiency_logit"])
    sufficiency = hop.get("evidence_sufficiency") or {}
    return float(sufficiency["yes_logprob"]) - float(sufficiency["no_logprob"])
