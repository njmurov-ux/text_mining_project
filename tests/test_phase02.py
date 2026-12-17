import json
from dataclasses import asdict

from src.data import (
    EligibleRef,
    Example,
    Paragraph,
    SubQuestion,
    answer_type,
    build_manifest,
    dependency_pattern,
    eligibility_reason,
    parse_example,
    resolve_question_collisions,
)
from src.common import append_jsonl, load_completed_keys
from src.evaluation import compute_exact, compute_f1, contains_token_span, normalize_answer, support_counts
from src.features import extract_hop_features
from src.generation import GenerationResult, align_answer_logprobs, parse_reader_output, stopped_by_token_budget
from src.pipeline import failure_category, gold_leak_flags, passage_answer_occurrence, run_sequential, score_trajectory, _prompt_key
from src.prompts import placeholder_ids, resolve_subquestion, substitute_placeholders
from src.recovery import run_recovery
from src.retrieval import QuestionRetriever, embedding_cache_key, reciprocal_rank_fusion
from src.uncertainty import fit_estimator
import pytest


def test_official_normalization_and_f1():
    assert normalize_answer("The Actor.") == "actor"
    assert compute_exact("Paris", "the paris") == 1
    assert compute_exact("Paris", "Lyon") == 0
    score = compute_f1("Steve Hillage", "Steve")
    assert abs(score - (2 * 1 * 0.5) / 1.5) < 1e-9
    counts = support_counts([0, 1, 2], [1, 3])
    assert counts["recall"] == 0.5
    assert counts["hit_all"] == 0.0


def test_placeholder_substitution_and_rendering():
    rendered = resolve_subquestion("#1 >> spouse", {1: "Steve Hillage"})
    assert rendered == 'For "Steve Hillage", identify the following: spouse.'
    assert ">>" not in rendered
    with pytest.raises(KeyError):
        substitute_placeholders("see #1 and #10", {1: "X"})
    assert placeholder_ids("see #1 and #10") == [1, 10]
    assert resolve_subquestion("Green >> performer", {}) == 'For "Green", identify the following: performer.'


def test_answer_token_logprobs_ignore_formatting():
    aligned = align_answer_logprobs(
        ["Ignore ", "Ada", " Lovelace"],
        [1, 2, 3],
        [-0.1, -0.4, -0.2],
        "Ada Lovelace",
    )
    assert aligned["confidence_aligned"] is True
    assert aligned["answer_token_ids"] == [2, 3]
    assert abs(aligned["mean_answer_logprob"] - (-0.3)) < 1e-9
    parsed, ok, abstained = parse_reader_output("  insufficient evidence  ")
    assert ok and abstained and parsed == "insufficient evidence"
    parsed, ok, _abstained = parse_reader_output("line one\nline two")
    assert parsed == "line one" and ok is False


def test_bm25_uses_titles_and_rrf_is_deterministic():
    paragraphs = [
        {"idx": 0, "title": "Cats", "text": "zzzz zzzz zzzz"},
        {"idx": 1, "title": "Other", "text": "dogs dogs dogs"},
    ]
    scored = QuestionRetriever().score("cats", paragraphs)
    assert scored.bm25_order[0] == 0
    assert reciprocal_rank_fusion([[1, 2], [2, 3]], k=60) == [2, 1, 3]


def test_two_hop_eligibility_and_inference_view():
    raw = {
        "id": "2hop__1_2",
        "question": "Who is the spouse of the Green performer?",
        "answer": "Miquette Giraudy",
        "answer_aliases": [],
        "answerable": True,
        "paragraphs": [
            {"idx": 0, "title": "Green", "paragraph_text": "Green is a musical work with a listed performer.", "is_supporting": True},
            {"idx": 1, "title": "Noise", "paragraph_text": "An unrelated sentence.", "is_supporting": False},
            {"idx": 2, "title": "Spouse", "paragraph_text": "A family relation is described in this paragraph.", "is_supporting": True},
        ],
        "question_decomposition": [
            {"id": 1, "question": "Green >> performer", "answer": "Steve Hillage", "paragraph_support_idx": 0},
            {"id": 2, "question": "#1 >> spouse", "answer": "Miquette Giraudy", "paragraph_support_idx": 2},
        ],
    }
    example = parse_example(raw)
    assert eligibility_reason(example) is None
    assert dependency_pattern(example) == "1:-|2:1"
    view = example.inference_view()
    encoded = json.dumps(view)
    assert "is_supporting" not in encoded
    assert "Miquette Giraudy" not in encoded
    assert "Steve Hillage" not in encoded
    blocked = parse_example({**raw, "id": "3hop1__1_2_3", "question_decomposition": raw["question_decomposition"] + [
        {"id": 3, "question": "#2 >> country", "answer": "France", "paragraph_support_idx": 1}
    ]})
    assert eligibility_reason(blocked).startswith("not_2hop")
    assert answer_type("1998") == "year"
    assert answer_type("12 May 1998") == "date"


def _result(answer: str, prompt: str) -> GenerationResult:
    return GenerationResult(
        raw_output=answer,
        parsed_answer=answer,
        parse_ok=True,
        abstained=False,
        truncated=False,
        answer_token_ids=[1],
        answer_token_logprobs=[-0.2],
        mean_answer_logprob=-0.2,
        min_answer_logprob=-0.2,
        confidence_aligned=True,
        prompt_tokens=10,
        generated_tokens=1,
        seconds=0.01,
        prompt_text=prompt,
        model_id="stub",
        model_revision="0",
    )


class StubReader:
    model_id = "stub"
    model_revision = "0"

    def answer(self, question, passages):
        answer = "Generated Bridge Entity" if "performer" in question else "Generated Final Answer"
        prompt = question + "\n" + "\n".join(passage["text"] for passage in passages)
        return _result(answer, prompt)


def _toy_example() -> Example:
    return Example(
        id="2hop__toy",
        question="Who is the spouse of the Green performer?",
        answer="Final Annotated Answer",
        answer_aliases=[],
        answerable=True,
        paragraphs=[
            Paragraph(0, "Green", "A passage about a recording.", False),
            Paragraph(1, "Noise", "Completely different material.", False),
            Paragraph(2, "Spouse", "Another unrelated paragraph.", True),
        ],
        decomposition=[
            SubQuestion(1, "1", "Green >> performer", "Annotated Bridge Entity", 0),
            SubQuestion(2, "2", "#1 >> spouse", "Final Annotated Answer", 2),
        ],
    )


def test_sequential_uses_generated_bridge_and_does_not_leak_gold():
    example = _toy_example()
    # The supporting flag on paragraph 0 is false here on purpose: the inference view
    # must not need it. Mark both supports so the example is only a pipeline fixture.
    example.paragraphs[0].is_supporting = True
    trajectory = run_sequential(
        example.inference_view(),
        QuestionRetriever(),
        StubReader(),
        method="bm25",
        depth=2,
    )
    assert trajectory["uses_gold"] is False
    assert trajectory["evidence_policy"] == "hop_local"
    assert "Generated Bridge Entity" in trajectory["hops"][1]["question"]
    assert "Annotated Bridge Entity" not in trajectory["hops"][1]["question"]
    assert gold_leak_flags(example, trajectory) == []
    features = extract_hop_features(trajectory["hops"][0])
    assert "exact_match" not in features
    with pytest.raises(ValueError):
        extract_hop_features({**trajectory["hops"][0], "gold": "hidden"})


def test_failure_categories_and_later_phases_are_closed():
    assert failure_category(True, False) == "potential_extraction_or_inference_failure"
    assert failure_category(False, False) == "potential_retrieval_failure"
    with pytest.raises(Exception):
        fit_estimator()
    with pytest.raises(Exception):
        run_recovery()


def test_split_manifest_is_disjoint_and_sized():
    def refs(source, count, salt):
        built = []
        for index in range(count):
            built.append(
                EligibleRef(
                    id=f"{source}-{salt}-{index}",
                    source=source,
                    answer_type=["other", "year", "number", "date", "yes_no"][index % 5],
                    normalized_question=f"{source} question {salt} {index}",
                    support_hashes=(f"{source}-{index % 7}",),
                    shape="2hop",
                    dependency="1:-|2:1",
                )
            )
        return built

    train = refs("train", 500, "a")
    validation = refs("validation", 450, "b")
    # A colliding question should be removed from the lower-priority split and refilled.
    manifest = build_manifest(
        train,
        validation,
        {"pilot": 40, "calibration": 300, "development": 100, "evaluation": 400},
        seed=20261217,
        dataset={"repo": "test", "revision": "test"},
    )
    ids = [question_id for split in manifest["splits"].values() for question_id in split["ids"]]
    assert len(ids) == len(set(ids)) == 840
    assert manifest["audit"]["exact_normalized_question_overlaps"] == []
    assert len(manifest["splits"]["evaluation"]["ids"]) == 400
    for name, counts in manifest["audit"]["answer_types"].items():
        assert set(counts) == {"other", "year", "number", "date", "yes_no"}
        assert min(counts.values()) >= 1
    assert asdict(train[0])["shape"] == "2hop"


def test_abstention_does_not_build_a_second_hop_query():
    example = _toy_example()

    class AbstainReader:
        model_id = "stub"
        model_revision = "rev-a"
        tokenizer_revision = "rev-a"
        quantization = "4bit"
        prompt_version = "reader_v1"

        def answer(self, question, passages):
            result = _result("insufficient evidence", question)
            result.abstained = True
            result.answer_state = "abstention"
            return result

    trajectory = run_sequential(example.inference_view(), QuestionRetriever(), AbstainReader(), "bm25", 2)
    assert trajectory["terminated"] is True
    assert trajectory["skipped_hops"] == [2]
    assert len(trajectory["hops"]) == 1
    assert "insufficient evidence" not in trajectory["hops"][0]["question"]
    scores = score_trajectory(example, trajectory, 2)
    assert scores["second_hop_attempted"] is False
    assert scores["final_abstained"] is True
    assert scores["final_exact_match"] == 0
    assert len(scores["hops"]) == 1
    assert scores["hops"][0]["support_recall"] is not None


def test_final_aliases_are_applied_to_every_system():
    example = _toy_example()
    example.answer = "Canonical Final"
    example.answer_aliases = ["Alias Final"]
    example.decomposition[1].answer = "Canonical Final"

    class AliasReader:
        model_id = "stub"
        model_revision = "rev-a"
        tokenizer_revision = "rev-a"
        quantization = "4bit"
        prompt_version = "reader_v1"

        def answer(self, question, passages):
            answer = "Generated Bridge Entity" if "performer" in question else "Alias Final"
            return _result(answer, question)

    sequential = run_sequential(example.inference_view(), QuestionRetriever(), AliasReader(), "bm25", 2)
    sequential_scores = score_trajectory(example, sequential, 2)
    assert sequential_scores["hops"][1]["exact_match"] == 0
    assert sequential_scores["final_exact_match"] == 1
    single = {
        "system": "single_step",
        "uses_gold": False,
        "evidence_policy": "hop_local",
        "final_prediction": "Alias Final",
        "hops": [
            {
                "hop": None,
                "question": example.question,
                "retrieved": [],
                "retrieval_scores": None,
                "generation": _result("Alias Final", example.question).as_dict(),
            }
        ],
    }
    single_scores = score_trajectory(example, single, 2)
    assert single_scores["final_exact_match"] == sequential_scores["final_exact_match"] == 1
    assert single_scores["final_token_f1"] == sequential_scores["final_token_f1"]


def test_answer_occurrence_does_not_cross_passage_boundaries():
    assert contains_token_span("beta gamma", "alpha beta\ngamma delta") is True
    retrieved = [
        {"title": "A", "text": "alpha beta"},
        {"title": "B", "text": "gamma delta"},
    ]
    found, status = passage_answer_occurrence("beta gamma", retrieved)
    assert found == 0 and status == "available"
    found, status = passage_answer_occurrence("insufficient evidence", retrieved)
    assert found is None and status == "not_applicable"
    hop = {
        "question": "Which token?",
        "retrieved": retrieved,
        "retrieval_scores": {},
        "generation": _result("beta gamma", "q").as_dict(),
    }
    features = extract_hop_features(hop)
    assert features["answer_in_retrieved"] == 0
    assert features["answer_occurrence_status"] == "available"


def test_cache_key_changes_with_revision_and_resume_skips_only_matching_rows(tmp_path):
    class ReaderA:
        model_id = "stub"
        model_revision = "rev-a"
        tokenizer_revision = "rev-a"
        quantization = "4bit"
        prompt_version = "reader_v1"

    class ReaderB(ReaderA):
        model_revision = "rev-b"
        tokenizer_revision = "rev-b"

    passages = [{"title": "T", "text": "body"}]
    decoding = {"do_sample": False, "max_new_tokens": 32}
    key_a = _prompt_key(ReaderA(), "Q", passages, decoding, "hop_local", "dense", 3)
    key_b = _prompt_key(ReaderB(), "Q", passages, decoding, "hop_local", "dense", 3)
    assert key_a != key_b
    assert embedding_cache_key("BAAI/bge-small-en-v1.5", "abc", "text") != embedding_cache_key(
        "BAAI/bge-small-en-v1.5", "def", "text"
    )
    path = tmp_path / "predictions.jsonl"
    append_jsonl(
        path,
        {
            "status": "completed",
            "system": "sequential",
            "question_id": "q1",
            "retrieval_method": "dense",
            "prompt_version": "reader_v1",
            "model_revision": "rev-a",
        },
    )
    fields = ("system", "question_id", "retrieval_method", "prompt_version", "model_revision")
    done = load_completed_keys(path, fields)
    assert ("sequential", "q1", "dense", "reader_v1", "rev-a") in done
    assert ("sequential", "q1", "dense", "reader_v2", "rev-a") not in done
    assert ("sequential", "q1", "dense", "reader_v1", "rev-b") not in done
    assert stopped_by_token_budget([1, 2], [2], 2) is False
    assert stopped_by_token_budget([1, 3], [2], 2) is True
    assert stopped_by_token_budget([1], [2], 2) is False


def test_exact_question_collision_prefers_evaluation():
    train = [
        EligibleRef(f"t{index}", "train", "other", f"q{index}", (f"h{index}",), "2hop", "1:-|2:1")
        for index in range(5)
    ]
    validation = [
        EligibleRef("e0", "validation", "other", "q0", ("hv",), "2hop", "1:-|2:1"),
        EligibleRef("e1", "validation", "other", "q9", ("hv2",), "2hop", "1:-|2:1"),
    ]
    assigned = {
        "evaluation": [validation[0]],
        "pilot": [train[0]],
        "development": [train[1]],
        "calibration": [train[2]],
    }
    kept, _replacements = resolve_question_collisions(
        assigned,
        {"train": train, "validation": validation},
        {"evaluation": 1, "pilot": 1, "development": 1, "calibration": 1},
    )
    ids = [ref.id for refs in kept.values() for ref in refs]
    assert len(ids) == len(set(ids)) == 4
    assert "e0" in ids
    assert "t0" not in ids
