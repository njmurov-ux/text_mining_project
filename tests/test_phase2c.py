"""Phase 2c corpus, packing, and feature helpers. No reader is loaded."""

from pathlib import Path

from src.corpus import build_shared_corpus
from src.common import load_config
from src.phase2c import (
    pack_passages,
    parse_reformulation,
    reformulation_messages,
    retriever_agreement,
    sufficiency_messages,
    yes_no_score,
)


def test_yes_no_score_is_a_two_way_normalization():
    assert abs(yes_no_score(0.0, 0.0) - 0.5) < 1e-9
    assert yes_no_score(0.0, -20.0) > 0.99
    assert yes_no_score(-20.0, 0.0) < 0.01


def test_agreement_uses_the_top_three_only():
    assert retriever_agreement([1, 2, 3], [3, 2, 9], 3) == 2 / 3
    assert retriever_agreement(["g1", "g2", "g3"], ["g1", "g2", "g3", "g4"], 3) == 1.0
    assert retriever_agreement([1, 2], [1, 2, 3], 3) is None


def test_reformulation_prompt_does_not_carry_an_answer():
    messages = reformulation_messages('For "Ada Lovelace", identify the following: place of birth.')
    blob = "\n".join(message["content"] for message in messages)
    assert "gold" not in blob.lower()
    assert "insufficient evidence" not in blob.lower()
    assert "Ada Lovelace" in blob


def test_sufficiency_prompt_omits_the_generated_answer():
    messages = sufficiency_messages("Who wrote it?", [{"title": "Note", "text": "Ada Lovelace wrote the note."}])
    blob = "\n".join(message["content"] for message in messages)
    assert "Answer:" not in blob
    assert "Ada Lovelace wrote the note." in blob
    assert "mere mention" in blob


def test_parse_reformulation_keeps_the_first_line():
    assert parse_reformulation('"Ada Lovelace birthplace"\nLondon') == "Ada Lovelace birthplace"


def test_packing_keeps_original_passages_and_drops_duplicates():
    original = [
        {"global_id": "g1", "title": "A", "text": "alpha " * 30},
        {"global_id": "g2", "title": "B", "text": "beta " * 30},
    ]
    additional = [
        {"global_id": "g2", "title": "B", "text": "beta " * 30},
        {"global_id": "g3", "title": "C", "text": "gamma " * 30},
        {"global_id": "g4", "title": "D", "text": "delta " * 400},
    ]

    def fits(passages) -> bool:
        return sum(len(item["text"]) for item in passages) <= 520

    packed = pack_passages(original, additional, fits)
    ids = [item["global_id"] for item in packed["passages"]]
    assert ids[:2] == ["g1", "g2"]
    assert "g3" in ids
    assert packed["new_evidence"] is True
    assert any(item["global_id"] == "g4" and item["reason"] == "budget" for item in packed["excluded"])


def test_shared_corpus_keeps_pilot_supports_and_skips_evaluation():
    data_dir = Path(r"D:\text_mining_cache\musique")
    train = data_dir / "musique_ans_v1.0_train.jsonl"
    if not train.exists():
        return
    manifest_path = Path(__file__).resolve().parents[1] / "artifacts" / "manifests" / "splits_v1.json"
    import json

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    corpus = build_shared_corpus(manifest, data_dir, load_config("configs/base.yaml"))
    assert corpus.n_before > corpus.n_after
    assert corpus.n_before <= 8800
    assert corpus.pilot_support_missing == []
    assert set(corpus.question_ids) == {"pilot", "development", "calibration"}
    assert len(corpus.question_ids["pilot"]) == 40
    evaluation_ids = set(manifest["splits"]["evaluation"]["ids"])
    assert evaluation_ids.isdisjoint(row["question_id"] for row in corpus.provenance)
