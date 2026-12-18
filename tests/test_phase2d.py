"""Phase 2d sampling, dedup, and retrieval accounting. No encoder is loaded."""

import numpy as np

from src.data import Example, Paragraph, SubQuestion
from src.phase2d import (
    add_document,
    constituent_ids_from_question_id,
    gold_bridge_queries,
    hop_metrics,
    hop_transitions,
    paired_bootstrap,
    select_diagnostic_ids,
)
from src.pipeline import oracle_bridge_queries


def test_gold_bridge_matches_the_existing_oracle_helper():
    example = Example(
        id="2hop__1_2",
        question="ignored",
        answer="Paris",
        answer_aliases=[],
        answerable=True,
        paragraphs=[Paragraph(0, "Film", "Ann directed it.", True), Paragraph(1, "Ann", "Ann was born in Paris.", True)],
        decomposition=[
            SubQuestion(1, "a", "Film >> director", "Ann", 0),
            SubQuestion(2, "b", "#1 >> place of birth", "Paris", 1),
        ],
    )
    assert gold_bridge_queries(example) == oracle_bridge_queries(example)
    assert gold_bridge_queries(example)[1][1] == 'For "Ann", identify the following: place of birth.'


def test_dedup_keeps_the_first_paragraph_in_scan_order():
    documents = []
    by_hash = {}
    first = add_document(documents, by_hash, "Same", "Alpha text")
    second = add_document(documents, by_hash, "Same", "Alpha text")
    third = add_document(documents, by_hash, "Other", "Beta text")
    assert first == second == 0
    assert third == 1
    assert documents[0]["global_id"] == "w000001"
    assert len(documents) == 2


def test_diagnostic_sample_avoids_reserved_ids_and_is_reproducible():
    reserved = {f"2hop__{index}_9" for index in range(10)}
    constituents = set()
    for question_id in reserved:
        constituents |= constituent_ids_from_question_id(question_id)
    candidates = []
    for index in range(400):
        overlap = index < 30
        left = "9" if overlap else str(1000 + index)
        candidates.append(
            {
                "question_id": f"2hop__{left}_{2000 + index}",
                "answer_type": "date" if index % 5 == 0 else "other",
                "constituents": {left, str(2000 + index)},
            }
        )
    first = select_diagnostic_ids(candidates, reserved, constituents, size=40, seed=20261217)
    second = select_diagnostic_ids(candidates, reserved, constituents, size=40, seed=20261217)
    assert first == second
    assert len(first) == 40
    assert reserved.isdisjoint(first)
    reserved_parts = constituents
    assert all(reserved_parts.isdisjoint(constituent_ids_from_question_id(question_id)) for question_id in first)


def test_coverage_failure_is_not_called_a_ranking_failure():
    missing = hop_metrics(None, False)
    ranked = hop_metrics(4, True)
    assert missing["coverage_failure"] is True
    assert missing["ranking_failure"] is False
    assert ranked["ranking_failure"] is True
    assert ranked["recall_at_10"] == 1
    assert ranked["recall_at_3"] == 0
    assert ranked["rr_at_10"] == 0.25


def test_subset_ranking_breaks_ties_by_row_index():
    from src.phase2d import rank_in_subset

    scores = np.asarray([0.2, 0.9, 0.9, 0.1], dtype=np.float32)
    result = rank_in_subset(scores, np.asarray([1, 2, 3]), support_row=2)
    assert result["coverage"] is True
    assert result["rank"] == 2
    assert result["top_rows"][0] == 1


def test_paired_bootstrap_is_question_level_and_fixed():
    ids = [str(index) for index in range(20)]
    left = {question_id: 1.0 for question_id in ids}
    right = {question_id: 1.0 if int(question_id) < 10 else 0.0 for question_id in ids}
    one = paired_bootstrap(ids, left, right, seed=5, draws=200)
    two = paired_bootstrap(ids, left, right, seed=5, draws=200)
    assert one["mean_difference"] == two["mean_difference"] == -0.5
    assert one["bootstrap_ci95"] == two["bootstrap_ci95"]
    assert one["bootstrap_ci95"][0] < one["mean_difference"] < one["bootstrap_ci95"][1]


def test_transitions_count_both_directions():
    assert hop_transitions([1, 1, 0, 0], [0, 1, 1, 0]) == {
        "success_to_failure": 1,
        "failure_to_success": 1,
        "stay_success": 1,
        "stay_failure": 1,
        "net": 0,
    }
