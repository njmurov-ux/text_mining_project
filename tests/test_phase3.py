"""Phase 3 corpus isolation, prompt identity, and the frozen selection rule."""

import json
from pathlib import Path

from src.phase3 import (
    append_unlabeled_file,
    apply_prompt_selection,
    clip_probability,
    connected_group_ids,
    corpus_fingerprint,
    questions_linked_to,
)
from src.prompts import SYSTEM_PROMPT_V2, SYSTEM_PROMPT_V2_BEST_EFFORT, SYSTEM_PROMPTS


def test_best_effort_changes_only_the_abstention_line():
    conservative = SYSTEM_PROMPT_V2.splitlines()
    best = SYSTEM_PROMPT_V2_BEST_EFFORT.splitlines()
    assert conservative[:-1] == best[:-1]
    assert "insufficient evidence" in conservative[-1]
    assert "insufficient evidence" not in SYSTEM_PROMPT_V2_BEST_EFFORT
    assert "most plausible short answer" in best[-1]
    assert SYSTEM_PROMPTS["reader_v2_best_effort"] == SYSTEM_PROMPT_V2_BEST_EFFORT


def test_unlabeled_validation_rows_keep_only_title_and_text(tmp_path: Path):
    path = tmp_path / "validation.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "2hop__secret_question",
                "question": "Who is hidden?",
                "answer": "Hidden Answer",
                "question_decomposition": [{"question": "secret >> relation", "answer": "bridge", "paragraph_support_idx": 0}],
                "paragraphs": [
                    {"idx": 1, "title": "Second", "paragraph_text": "Beta", "is_supporting": True},
                    {"idx": 0, "title": "First", "paragraph_text": "Alpha", "is_supporting": False},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    documents = []
    by_hash = {}
    seen = append_unlabeled_file(documents, by_hash, path)
    assert seen == 2
    assert [doc["title"] for doc in documents] == ["First", "Second"]
    blob = json.dumps(documents)
    assert "Hidden Answer" not in blob
    assert "secret" not in blob
    assert "is_supporting" not in blob
    again = append_unlabeled_file(documents, by_hash, path)
    assert again == 2
    assert len(documents) == 2


def test_prompt_selection_rule_flags_a_five_point_drop_and_ignores_error_counts():
    conservative = {"coverage": 0.70, "semantic_success": 0.62, "final_exact_match": 0.40}
    acceptable = {"coverage": 0.84, "semantic_success": 0.58, "final_exact_match": 0.38}
    too_large = {"coverage": 0.90, "semantic_success": 0.55, "final_exact_match": 0.40}
    no_gain = {"coverage": 0.70, "semantic_success": 0.63, "final_exact_match": 0.41}
    assert apply_prompt_selection(conservative, acceptable)["selected_prompt"] == "reader_v2_best_effort"
    paused = apply_prompt_selection(conservative, too_large)
    assert paused["decision"] == "pause"
    assert paused["selected_prompt"] is None
    assert apply_prompt_selection(conservative, no_gain)["selected_prompt"] == "reader_v2"
    assert "factual_error" not in apply_prompt_selection(conservative, acceptable)


def test_constituent_groups_and_probability_clip():
    groups = connected_group_ids(["2hop__1_2", "2hop__2_3", "2hop__9_8"])
    assert groups["2hop__1_2"] == groups["2hop__2_3"]
    assert groups["2hop__1_2"] != groups["2hop__9_8"]
    assert questions_linked_to(["2hop__1_2", "2hop__9_8"], ["2hop__2_4"]) == ["2hop__1_2"]
    assert clip_probability(0.0) == 1e-4
    assert clip_probability(1.0) == 1 - 1e-4
    assert corpus_fingerprint([{"global_id": "w000001", "content_hash": "abc"}])
