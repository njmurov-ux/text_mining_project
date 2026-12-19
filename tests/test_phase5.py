from src.phase4 import choose_trajectory
from src.phase5 import mixture_weights, policy_decision, random_budget


SPEC = {
    "coefficients": [1.5],
    "intercept": 2.0,
    "scaler_mean": [16.0],
    "scaler_scale": [13.0],
    "hop2_delta": -0.9392949771033211,
}


def _hop(logit: float, score: float) -> dict:
    return {
        "features_preview": {"sufficiency_logit": logit},
        "evidence_sufficiency": {"score": score, "yes_logprob": logit, "no_logprob": 0.0},
    }


def test_intervention_uses_the_ordinary_context_not_the_recovered_context():
    trajectories = {
        "R00": {"terminated": False, "hops": [_hop(-20.0, 0.1), _hop(20.0, 0.9)]},
        "R10": {"terminated": False, "hops": [_hop(20.0, 0.9), _hop(20.0, 0.9)]},
        "R01": {"terminated": False, "hops": [_hop(-20.0, 0.1), _hop(20.0, 0.9)]},
        "R11": {"terminated": False, "hops": [_hop(20.0, 0.9), _hop(20.0, 0.9)]},
    }
    decision = policy_decision(trajectories, SPEC, "adjusted")
    assert decision["hop1_intervene"] is True
    assert decision["parent_trajectory"] == "R10"
    assert decision["trajectory"] == "R10"


def test_random_budget_works_for_sample_sizes_other_than_100():
    small = random_budget(7, 2, 3, 5, 6)
    assert small["q1"] == 2 / 7
    assert small["expected_reach"] == (1 - 2 / 7) * 5 + (2 / 7) * 6
    large = random_budget(400, 64, 120, 340, 350)
    assert large["q1"] == 64 / 400
    assert large["q2"] <= 1
    empty = random_budget(5, 0, 0, 0, 0)
    assert empty["q2"] == 0.0
    assert empty["expected_reach"] == 0.0


def test_mixture_weights_sum_to_one():
    weights = mixture_weights(0.2, 0.4, True, False)
    assert abs(sum(weights.values()) - 1.0) < 1e-12
    stopped = {
        "R00": {"terminated": True, "hops": [{}]},
        "R10": {"terminated": False, "hops": [{}, {}]},
        "R01": {"terminated": True, "hops": [{}]},
        "R11": {"terminated": False, "hops": [{}, {}]},
    }
    assert choose_trajectory(False, True, stopped) == "R00"
