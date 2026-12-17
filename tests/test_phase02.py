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
from src.evaluation import compute_exact, compute_f1, normalize_answer, support_counts
from src.features import extract_hop_features
from src.generation import GenerationResult, align_answer_logprobs, parse_reader_output
from src.pipeline import failure_category, gold_leak_flags, run_sequential
from src.prompts import placeholder_ids, resolve_subquestion, substitute_placeholders
from src.recovery import run_recovery
from src.retrieval import QuestionRetriever, reciprocal_rank_fusion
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
