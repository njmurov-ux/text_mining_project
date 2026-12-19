import numpy as np

from src.generation import GenerationResult
from src.phase4 import (
    calibrated_probability,
    choose_trajectory,
    corrected_prompt_version,
    final_output_state,
    fit_hop2_intercept,
    intervene,
    s1_linear,
)
from src.prompts import SYSTEM_PROMPT_V2


SPEC = {
    "coefficients": [1.5],
    "intercept": 2.0,
    "scaler_mean": [16.0],
    "scaler_scale": [13.0],
}


def test_hop2_intercept_preserves_ranking_and_can_lower_probability():
    logits = np.array([-8.0, -1.0, 4.0, 12.0, 20.0])
    linear = np.array([s1_linear(SPEC, value) for value in logits])
    labels = np.array([0, 0, 1, 0, 1])
    delta = fit_hop2_intercept(labels, linear)
    before = [calibrated_probability(SPEC, value, 2, 0.0) for value in logits]
    after = [calibrated_probability(SPEC, value, 2, delta) for value in logits]
    assert list(np.argsort(before)) == list(np.argsort(after))
    assert delta < 0
    assert intervene(0.49)
    assert not intervene(0.5)


def test_policy_uses_the_trajectory_that_matches_its_own_decisions():
    trajectories = {
        "R00": {"terminated": False, "hops": [{}, {}]},
        "R10": {"terminated": False, "hops": [{}, {}]},
        "R01": {"terminated": False, "hops": [{}, {}]},
        "R11": {"terminated": False, "hops": [{}, {}]},
    }
    assert choose_trajectory(False, False, trajectories) == "R00"
    assert choose_trajectory(False, True, trajectories) == "R01"
    assert choose_trajectory(True, False, trajectories) == "R10"
    assert choose_trajectory(True, True, trajectories) == "R11"
    stopped = {
        "R00": {"terminated": True, "hops": [{}]},
        "R10": {"terminated": False, "hops": [{}, {}]},
        "R01": {"terminated": True, "hops": [{}]},
        "R11": {"terminated": False, "hops": [{}, {}]},
    }
    assert choose_trajectory(False, True, stopped) == "R00"
    assert choose_trajectory(True, True, stopped) == "R11"


def test_abstention_and_truncation_are_not_valid_final_answers():
    assert final_output_state({"parsed_answer": "insufficient evidence", "parse_ok": True, "truncated": False}) == "abstention"
    assert final_output_state({"parsed_answer": "Lynn, Massachusetts", "parse_ok": True, "truncated": False}) == "valid"
    assert final_output_state({"parsed_answer": "Paris", "parse_ok": True, "truncated": True}) == "malformed"
    assert final_output_state({"parsed_answer": "", "parse_ok": False, "truncated": False}) == "malformed"


def test_rendered_reader_v2_prompt_is_not_reported_as_reader_v1():
    prompt = SYSTEM_PROMPT_V2 + "\nQuestion: where?"
    assert corrected_prompt_version({"prompt_version": "reader_v1", "prompt_text": prompt}) == "reader_v2"
    result = GenerationResult(
        raw_output="Paris",
        parsed_answer="Paris",
        parse_ok=True,
        abstained=False,
        truncated=False,
        answer_token_ids=[],
        answer_token_logprobs=[],
        mean_answer_logprob=None,
        min_answer_logprob=None,
        confidence_aligned=True,
        prompt_tokens=1,
        generated_tokens=1,
        seconds=0.0,
        prompt_text=prompt,
        model_id="local",
        model_revision=None,
        prompt_version="reader_v2",
    )
    assert result.as_dict()["prompt_version"] == "reader_v2"
