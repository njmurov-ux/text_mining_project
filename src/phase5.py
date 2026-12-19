"""Frozen Phase 5 policy decisions and the matched random-recovery budget.

Intervention probabilities are read from the ordinary pre-recovery context.
The hop-2 probability uses the ordinary hop-2 context of the trajectory chosen
at hop 1. A terminated first hop does not start hop 2.
"""

from __future__ import annotations

from typing import Mapping

from src.phase4 import calibrated_probability, choose_trajectory, intervene


def ordinary_logit(hop: Mapping) -> float:
    features = hop.get("features_preview") or {}
    if "sufficiency_logit" in features:
        return float(features["sufficiency_logit"])
    sufficiency = hop.get("evidence_sufficiency") or {}
    return float(sufficiency["yes_logprob"]) - float(sufficiency["no_logprob"])


def policy_decision(trajectories: Mapping[str, Mapping], spec: Mapping, kind: str = "adjusted") -> dict:
    """Return hop decisions for one question.

    kind is adjusted, unadjusted, or raw. Hop-2 scores come from the ordinary
    context of the first-hop trajectory selected by this same rule.
    """
    ordinary = trajectories["R00"]
    recovered = trajectories["R10"]
    hop1 = ordinary["hops"][0]
    if kind == "raw":
        hop1_score = float(hop1["evidence_sufficiency"]["score"])
        hop1_intervene = hop1_score < 0.5
    else:
        hop1_score = calibrated_probability(spec, ordinary_logit(hop1), 1)
        hop1_intervene = intervene(hop1_score)
    parent_name = "R10" if hop1_intervene else "R00"
    parent = recovered if hop1_intervene else ordinary
    hop2_score = None
    hop2_intervene = False
    if len(parent["hops"]) > 1 and not parent.get("terminated"):
        hop2 = parent["hops"][1]
        if kind == "raw":
            hop2_score = float(hop2["evidence_sufficiency"]["score"])
            hop2_intervene = hop2_score < 0.5
        else:
            delta = float(spec["hop2_delta"]) if kind == "adjusted" else 0.0
            hop2_score = calibrated_probability(spec, ordinary_logit(hop2), 2, delta)
            hop2_intervene = intervene(hop2_score)
    trajectory = choose_trajectory(hop1_intervene, hop2_intervene, trajectories)
    return {
        "hop1_score": hop1_score,
        "hop1_intervene": hop1_intervene,
        "hop2_score": hop2_score,
        "hop2_intervene": hop2_intervene,
        "trajectory": trajectory,
        "parent_trajectory": parent_name,
    }


def random_budget(n: int, hop1_interventions: int, hop2_interventions: int, reach_ordinary: int, reach_recovered: int) -> dict:
    """Match random intervention rates to the observed P5 counts."""
    if n <= 0:
        raise ValueError("Random recovery needs at least one question.")
    q1 = hop1_interventions / n
    expected_reach = (1.0 - q1) * reach_ordinary + q1 * reach_recovered
    capped = False
    if expected_reach <= 0:
        q2 = 0.0
    else:
        raw = hop2_interventions / expected_reach
        capped = raw > 1.0
        q2 = min(1.0, raw)
    return {
        "n": n,
        "q1": q1,
        "q2": q2,
        "expected_reach": expected_reach,
        "q2_capped": capped,
        "uncapped_q2": None if expected_reach <= 0 else hop2_interventions / expected_reach,
    }


def mixture_weights(q1: float, q2: float, reach_ordinary: bool, reach_recovered: bool) -> dict[str, float]:
    return {
        "R00": (1.0 - q1) * ((1.0 - q2) if reach_ordinary else 1.0),
        "R01": (1.0 - q1) * (q2 if reach_ordinary else 0.0),
        "R10": q1 * ((1.0 - q2) if reach_recovered else 1.0),
        "R11": q1 * (q2 if reach_recovered else 0.0),
    }
