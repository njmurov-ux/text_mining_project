import numpy as np

from src.phase3b import assign_folds, bridge_usability, cross_validate, is_prose_refusal, sufficiency_logit


def test_logit_uses_saved_logprobs_not_a_rounded_score():
    assert sufficiency_logit(0.0, -25.0) == 25.0
    assert sufficiency_logit(-2.5, -0.1) == -2.4


def test_phase3_refusals_are_not_bridges_and_comma_names_are():
    cases = [
        ("insufficient evidence", True, False, "abstention"),
        ("Unknown", True, False, "abstention"),
        ("The passages do not provide the director of \"The Happy Road.\" Therefore, no valid director can be identified from the given text.", True, False, "abstention"),
        ("The provided passages do not mention the screenwriter of \"Badshahi Angti.\" Therefore, based on the information given, the screenwriter cannot be identified.", True, True, "malformed"),
        ("", True, False, "malformed"),
        ("The provided passages do not contain information about the place of death of Vasily Radlov.\nTherefore, no valid answer can be extracted.", False, False, "malformed"),
        ("Lynn, Massachusetts", True, False, "valid"),
        ("Dallas, Texas", True, False, "valid"),
        ("John Boles and Doris Nolan", True, False, "valid"),
    ]
    for text, parse_ok, truncated, expected in cases:
        assert bridge_usability(text, parse_ok, truncated) == expected, text
    assert is_prose_refusal("No one sings with John Mayer on \"Who You Love.\" The passage does not state that anyone else sings.")
    assert not is_prose_refusal("Lynn, Massachusetts")


def test_s0_prevalence_comes_from_the_training_fold_only():
    y = np.array([1, 1, 1, 1, 0, 0, 1, 1, 0, 1])
    x = np.column_stack([y.astype(float), np.arange(len(y))])
    groups = [f"g{index}" for index in range(len(y))]
    result = cross_validate(x, y, groups, ["only"])
    for fold in result["folds"]:
        if fold["status"] != "fit":
            continue
        test = result["fold_ids"] == fold["fold"]
        train_mean = float(y[~test].mean())
        assert abs(fold["train_prevalence"] - train_mean) < 1e-12
        assert np.allclose(result["s0"][test], train_mean)


def test_groups_can_be_assigned_before_ambiguous_rows_are_dropped():
    labels = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    groups = ["a", "a", "b", "b", "c", "d", "e", "f", "g", "h"]
    fold_ids = assign_folds(labels, groups)
    assert fold_ids[0] == fold_ids[1]
    assert fold_ids[2] == fold_ids[3]
    assert len(set(fold_ids.tolist())) == 5
