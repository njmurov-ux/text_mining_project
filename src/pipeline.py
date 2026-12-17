"""Baseline question-answering trajectories.

Normal systems receive an inference view with annotated answers and supporting
labels removed. Oracle systems are separate functions and are not baselines.
The main sequential system does not keep first-hop passages in the second-hop
reader context. That choice is deliberate: MuSiQue's second sub-question is
constructed to be answerable from its own paragraph once the bridge entity is
known, and retaining the first hop would confound the error-propagation contrast.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

from src.evaluation import answer_state, contains_token_span, exact_match, is_abstention, support_counts, token_f1
from src.generation import GenerationResult
from src.passages import format_passage
from src.prompts import ABSTAIN_STRING, PROMPT_VERSION, RENDER_VERSION, logical_prompt, resolve_subquestion
from src.retrieval import QuestionRetriever, public_score_summary

MAIN_EVIDENCE_POLICY = "hop_local"


def _prompt_key(
    reader,
    question: str,
    passages: Sequence[Mapping[str, str]],
    decoding: Mapping[str, Any],
    evidence_policy: str,
    retrieval_method: str,
    depth: int,
) -> str:
    prompt_version = getattr(reader, "prompt_version", PROMPT_VERSION)
    payload = json.dumps(
        {
            "model_id": reader.model_id,
            "model_revision": reader.model_revision,
            "tokenizer_revision": getattr(reader, "tokenizer_revision", None),
            "quantization": getattr(reader, "quantization", None),
            "prompt_version": prompt_version,
            "render_version": RENDER_VERSION,
            "decoding": dict(decoding),
            "evidence_policy": evidence_policy,
            "retrieval_method": retrieval_method,
            "depth": depth,
            "logical_prompt": logical_prompt(question, passages, prompt_version),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _hop_record(
    hop: int | None,
    question: str,
    scored,
    selected,
    generation: GenerationResult,
    evidence_policy: str,
) -> dict[str, Any]:
    return {
        "hop": hop,
        "question": question,
        "evidence_policy": evidence_policy,
        "retrieved": [passage.as_dict() for passage in selected],
        "retrieval_scores": public_score_summary(scored) if scored is not None else None,
        "generation": generation.as_dict(),
        "prompt_text": generation.prompt_text,
    }


def _read(
    reader,
    cache: dict[str, GenerationResult] | None,
    question: str,
    passages: Sequence[Mapping[str, str]],
    decoding: Mapping[str, Any],
    *,
    evidence_policy: str,
    retrieval_method: str,
    depth: int,
) -> GenerationResult:
    prompt_passages = [{"title": passage["title"], "text": passage["text"]} for passage in passages]
    if cache is None:
        return reader.answer(question, prompt_passages)
    key = _prompt_key(reader, question, prompt_passages, decoding, evidence_policy, retrieval_method, depth)
    cached = cache.get(key)
    if cached is not None:
        return cached
    result = reader.answer(question, prompt_passages)
    cache[key] = result
    return result


def usable_answer(generation: GenerationResult | Mapping[str, Any]) -> str:
    if isinstance(generation, GenerationResult):
        return answer_state(generation.parsed_answer, generation.parse_ok, generation.abstained)
    stored = generation.get("answer_state")
    if stored in {"valid", "abstention", "malformed"}:
        return stored
    return answer_state(generation.get("parsed_answer"), bool(generation.get("parse_ok")), generation.get("abstained"))


def run_single_step(view: Mapping[str, Any], retriever: QuestionRetriever, reader, method: str, depth: int, cache=None, decoding=None) -> dict[str, Any]:
    scored = retriever.score(view["question"], view["paragraphs"])
    selected = scored.top(method, depth)
    generation = _read(
        reader,
        cache,
        view["question"],
        [item.as_prompt_passage() for item in selected],
        decoding or {},
        evidence_policy=MAIN_EVIDENCE_POLICY,
        retrieval_method=method,
        depth=depth,
    )
    return {
        "system": "single_step",
        "uses_gold": False,
        "evidence_policy": MAIN_EVIDENCE_POLICY,
        "retrieval_method": method,
        "hops": [_hop_record(None, view["question"], scored, selected, generation, MAIN_EVIDENCE_POLICY)],
    }


def run_sequential(
    view: Mapping[str, Any],
    retriever: QuestionRetriever,
    reader,
    method: str,
    depth: int,
    cache=None,
    decoding=None,
    retain_prior_evidence: bool = False,
) -> dict[str, Any]:
    if len(view["subquestions"]) != 2:
        raise ValueError("The sequential baseline is defined for two-hop questions.")
    policy = "accumulate_prior" if retain_prior_evidence else MAIN_EVIDENCE_POLICY
    first_question = resolve_subquestion(view["subquestions"][0], {})
    scored_first = retriever.score(first_question, view["paragraphs"])
    selected_first = scored_first.top(method, depth)
    generation_first = _read(
        reader,
        cache,
        first_question,
        [item.as_prompt_passage() for item in selected_first],
        decoding or {},
        evidence_policy=policy,
        retrieval_method=method,
        depth=depth,
    )
    first_record = _hop_record(1, first_question, scored_first, selected_first, generation_first, policy)
    state = usable_answer(generation_first)
    if state != "valid":
        return {
            "system": "sequential",
            "uses_gold": False,
            "evidence_policy": policy,
            "retrieval_method": method,
            "terminated": True,
            "termination_reason": f"hop1_{state}",
            "skipped_hops": [2],
            "second_hop_attempted": False,
            "final_prediction": ABSTAIN_STRING,
            "hops": [first_record],
        }
    second_question = resolve_subquestion(view["subquestions"][1], {1: generation_first.parsed_answer})
    scored_second = retriever.score(second_question, view["paragraphs"])
    selected_second = scored_second.top(method, depth)
    second_passages = [item.as_prompt_passage() for item in selected_second]
    if retain_prior_evidence:
        seen = {passage.idx for passage in selected_second}
        for passage in selected_first:
            if passage.idx not in seen:
                second_passages.append(passage.as_prompt_passage())
                seen.add(passage.idx)
    generation_second = _read(
        reader,
        cache,
        second_question,
        second_passages,
        decoding or {},
        evidence_policy=policy,
        retrieval_method=method,
        depth=depth,
    )
    return {
        "system": "sequential",
        "uses_gold": False,
        "evidence_policy": policy,
        "retrieval_method": method,
        "terminated": False,
        "termination_reason": None,
        "skipped_hops": [],
        "second_hop_attempted": True,
        "final_prediction": generation_second.parsed_answer,
        "hops": [
            first_record,
            _hop_record(2, second_question, scored_second, selected_second, generation_second, policy),
        ],
    }


def run_oracle_evidence_hops(example, reader, cache=None, decoding=None) -> dict[str, Any]:
    """Extraction ceiling. Uses the annotated bridge answer and the annotated paragraph.

    This is a diagnostic, not a system that can be deployed or fairly compared as a baseline.
    """
    hops = []
    for step in example.decomposition:
        prior = {earlier.position: earlier.answer for earlier in example.decomposition if earlier.position < step.position}
        question = resolve_subquestion(step.question, prior)
        paragraph = next(item for item in example.paragraphs if item.idx == step.paragraph_support_idx)
        passages = [{"title": paragraph.title, "text": paragraph.text}]
        generation = _read(
            reader,
            cache,
            question,
            passages,
            decoding or {},
            evidence_policy="gold_paragraph",
            retrieval_method="oracle_evidence",
            depth=1,
        )
        hops.append(
            {
                "hop": step.position,
                "question": question,
                "evidence_policy": "gold_paragraph",
                "retrieved": [
                    {
                        "idx": paragraph.idx,
                        "title": paragraph.title,
                        "text": paragraph.text,
                        "score": None,
                        "rank": 1,
                        "method": "oracle_evidence",
                    }
                ],
                "retrieval_scores": None,
                "generation": generation.as_dict(),
                "prompt_text": generation.prompt_text,
            }
        )
    return {"system": "oracle_evidence_hops", "uses_gold": True, "evidence_policy": "gold_paragraph", "hops": hops}


def run_oracle_evidence_full(example, reader, cache=None, decoding=None) -> dict[str, Any]:
    """Original question plus every annotated supporting paragraph, in hop order."""
    passages = []
    retrieved = []
    for step in example.decomposition:
        paragraph = next(item for item in example.paragraphs if item.idx == step.paragraph_support_idx)
        if any(item["idx"] == paragraph.idx for item in retrieved):
            continue
        passages.append({"title": paragraph.title, "text": paragraph.text})
        retrieved.append(
            {
                "idx": paragraph.idx,
                "title": paragraph.title,
                "text": paragraph.text,
                "score": None,
                "rank": len(retrieved) + 1,
                "method": "oracle_evidence",
            }
        )
    generation = _read(
        reader,
        cache,
        example.question,
        passages,
        decoding or {},
        evidence_policy="gold_chain",
        retrieval_method="oracle_evidence",
        depth=len(passages),
    )
    return {
        "system": "oracle_evidence_full",
        "uses_gold": True,
        "evidence_policy": "gold_chain",
        "hops": [
            {
                "hop": None,
                "question": example.question,
                "evidence_policy": "gold_chain",
                "retrieved": retrieved,
                "retrieval_scores": None,
                "generation": generation.as_dict(),
                "prompt_text": generation.prompt_text,
            }
        ],
    }


def run_oracle_intermediate(
    example,
    retriever: QuestionRetriever,
    reader,
    method: str,
    depth: int,
    cache=None,
    decoding=None,
    retain_prior_evidence: bool = False,
) -> dict[str, Any]:
    """Replace only the bridge answer with the annotation, then retrieve and read hop 2.

    Hop 1 is the ordinary generated hop, so it can be paired with the sequential system.
    """
    view = example.inference_view()
    sequential = run_sequential(
        view,
        retriever,
        reader,
        method,
        depth,
        cache=cache,
        decoding=decoding,
        retain_prior_evidence=retain_prior_evidence,
    )
    gold_bridge = example.decomposition[0].answer
    second_raw = view["subquestions"][1]
    second_question = resolve_subquestion(second_raw, {1: gold_bridge})
    scored = retriever.score(second_question, view["paragraphs"])
    selected = scored.top(method, depth)
    passages = [item.as_prompt_passage() for item in selected]
    if retain_prior_evidence:
        seen = {item.idx for item in selected}
        for item in sequential["hops"][0]["retrieved"]:
            if item["idx"] not in seen:
                passages.append({"title": item["title"], "text": item["text"]})
                seen.add(item["idx"])
    generation = _read(
        reader,
        cache,
        second_question,
        passages,
        decoding or {},
        evidence_policy=policy,
        retrieval_method=method,
        depth=depth,
    )
    policy = sequential["evidence_policy"]
    return {
        "system": "oracle_intermediate",
        "uses_gold": True,
        "evidence_policy": policy,
        "retrieval_method": method,
        "hops": [
            sequential["hops"][0],
            _hop_record(2, second_question, scored, selected, generation, policy),
        ],
    }


def score_trajectory(example, trajectory: Mapping[str, Any], depth: int) -> dict[str, Any]:
    """Attach evaluation labels. These fields are not model features."""
    hops = []
    for hop in trajectory["hops"]:
        retrieved_ids = [item["idx"] for item in hop["retrieved"]]
        if hop["hop"] in (1, 2):
            step = example.decomposition[hop["hop"] - 1]
            gold_answers = [step.answer]
            gold_support = [step.paragraph_support_idx]
        else:
            gold_answers = [example.answer, *example.answer_aliases]
            gold_support = example.gold_support_idxs()
        prediction = hop["generation"]["parsed_answer"]
        support = support_counts(retrieved_ids, gold_support)
        occurrence, occurrence_status = passage_answer_occurrence(prediction, hop["retrieved"])
        hops.append(
            {
                "hop": hop["hop"],
                "exact_match": exact_match(prediction, gold_answers),
                "token_f1": token_f1(prediction, gold_answers),
                "abstained": is_abstention(prediction),
                "answer_state": usable_answer(hop["generation"]),
                "parse_ok": hop["generation"]["parse_ok"],
                "support_recall": support["recall"],
                "support_precision": support["precision"],
                "support_hit": support["hit_all"],
                "gold_rank": _gold_rank(hop, gold_support),
                "answer_span_in_retrieved": occurrence,
                "answer_occurrence_status": occurrence_status,
                "prediction": prediction,
                "gold": gold_answers,
            }
        )
    final_prediction = trajectory.get("final_prediction")
    if final_prediction is None:
        final_prediction = hops[-1]["prediction"] if hops else ""
    final_references = [example.answer, *example.answer_aliases]
    attempted = trajectory.get("second_hop_attempted")
    if attempted is None:
        attempted = any(hop["hop"] == 2 for hop in hops)
    return {
        "question_id": example.id,
        "system": trajectory["system"],
        "uses_gold": trajectory["uses_gold"],
        "retrieval_method": trajectory.get("retrieval_method"),
        "evidence_policy": trajectory["evidence_policy"],
        "depth": depth,
        "final_exact_match": exact_match(final_prediction, final_references),
        "final_token_f1": token_f1(final_prediction, final_references),
        "final_prediction": final_prediction,
        "final_abstained": is_abstention(final_prediction),
        "terminated": bool(trajectory.get("terminated")),
        "termination_reason": trajectory.get("termination_reason"),
        "skipped_hops": list(trajectory.get("skipped_hops") or []),
        "second_hop_attempted": bool(attempted),
        "hops": hops,
    }


def passage_answer_occurrence(answer: str, retrieved: Sequence[Mapping[str, Any]]) -> tuple[int | None, str]:
    """Match the answer inside each passage the reader saw, including its title.

    Abstentions are not factual strings, so the feature is not applicable.
    A span that would exist only by joining two passages does not count.
    """
    state = answer_state(answer, bool((answer or "").strip()), is_abstention(answer))
    if state != "valid":
        return None, "not_applicable"
    visible = [format_passage(item.get("title") or "", item.get("text") or "") for item in retrieved]
    found = any(contains_token_span(answer, passage) for passage in visible)
    return int(found), "available"


def _gold_rank(hop: Mapping[str, Any], gold_support: Sequence[int]) -> dict[str, int | None]:
    ranks = {}
    scores = hop.get("retrieval_scores") or {}
    for method, order_key in (("bm25", "bm25_order"), ("dense", "dense_order"), ("hybrid", "hybrid_order")):
        order = scores.get(order_key)
        if not order or not gold_support:
            ranks[method] = None
            continue
        positions = []
        for gold in gold_support:
            if gold in order:
                positions.append(order.index(gold) + 1)
        ranks[method] = min(positions) if positions else None
    return ranks


def gold_leak_flags(example, trajectory: Mapping[str, Any]) -> list[str]:
    """Flag annotation strings that entered a normal-system prompt without being in the evidence."""
    if trajectory.get("uses_gold"):
        return []
    flags = []
    generated_bridge = None
    for hop in trajectory["hops"]:
        prompt = hop.get("prompt_text") or ""
        if "is_supporting" in prompt or "paragraph_support_idx" in prompt or "answer_aliases" in prompt:
            flags.append(f"hop{hop['hop']}:annotation_field_name")
        passages = "\n".join(item.get("text", "") for item in hop["retrieved"])
        titles = "\n".join(item.get("title", "") for item in hop["retrieved"])
        visible = passages + "\n" + titles
        if hop["hop"] == 1:
            generated_bridge = hop["generation"]["parsed_answer"]
            gold_hop1 = example.decomposition[0].answer
            if gold_hop1 and len(gold_hop1) >= 5 and gold_hop1 in hop["question"] and gold_hop1 not in visible:
                flags.append("hop1:gold_in_subquestion")
        forbidden = []
        if hop["hop"] == 2 and generated_bridge is not None:
            if generated_bridge and generated_bridge not in prompt:
                flags.append("hop2:generated_bridge_not_substituted")
            gold_bridge = example.decomposition[0].answer
            if generated_bridge != gold_bridge:
                forbidden.append(("gold_bridge", gold_bridge))
            forbidden.append(("gold_hop2", example.decomposition[1].answer))
        if hop["hop"] in (None, 2) or trajectory["system"] == "single_step":
            forbidden.append(("gold_final", example.answer))
            for alias in example.answer_aliases:
                forbidden.append(("gold_alias", alias))
        if hop["hop"] == 1:
            forbidden.append(("gold_hop1", example.decomposition[0].answer))
        for label, text in forbidden:
            if text and len(text) >= 5 and text in prompt and text not in visible and text != generated_bridge:
                flags.append(f"hop{hop['hop']}:{label}")
    return flags


def oracle_bridge_queries(example) -> list[tuple[int, str, list[int]]]:
    """Per-hop queries that substitute annotated earlier answers.

    These queries diagnose the retriever. They are not used by the normal
    sequential system, which substitutes the generated answer instead.
    """
    queries = []
    for step in example.decomposition:
        prior = {earlier.position: earlier.answer for earlier in example.decomposition if earlier.position < step.position}
        question = resolve_subquestion(step.question, prior)
        queries.append((step.position, question, [step.paragraph_support_idx]))
    return queries


def failure_category(support_retrieved: bool, answer_correct: bool) -> str:
    if support_retrieved and answer_correct:
        return "grounded_success_candidate"
    if not support_retrieved and answer_correct:
        return "correct_without_annotated_evidence"
    if support_retrieved and not answer_correct:
        return "potential_extraction_or_inference_failure"
    return "potential_retrieval_failure"


def retrieval_only_metrics(scored, gold_idxs: Sequence[int], methods: Sequence[str], depth: int) -> dict[str, Any]:
    metrics = {}
    for method in methods:
        if method == "dense" and scored.dense_order is None:
            continue
        if method == "hybrid" and scored.hybrid_order is None:
            continue
        selected = [passage.idx for passage in scored.top(method, depth)]
        counts = support_counts(selected, gold_idxs)
        order = scored.order_for(method)
        ranks = [order.index(gold) + 1 for gold in gold_idxs if gold in order]
        metrics[method] = {
            "recall_at_k": counts["recall"],
            "precision_at_k": counts["precision"],
            "hit_all": counts["hit_all"],
            "best_gold_rank": min(ranks) if ranks else None,
        }
    return metrics
