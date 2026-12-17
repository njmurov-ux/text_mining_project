"""MuSiQue-Ans loading, eligibility, immutable splits, and dataset description.

The inference view drops annotated answers, aliases, and supporting-paragraph
labels. Gold fields remain available to the evaluation code through the
original example object, which the reader is not given.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

from src.evaluation import (
    contains_token_span,
    get_tokens,
    normalize_answer,
    token_recall,
)
from src.prompts import placeholder_ids, render_decomposition

MONTH_PATTERN = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\b",
    re.IGNORECASE,
)
YEAR_PATTERN = re.compile(r"^(1[0-9]{3}|20[0-9]{2})$")
NUMBER_PATTERN = re.compile(r"^[-+]?\d[\d,]*(?:\.\d+)?$")
SPLIT_PRIORITY = ("evaluation", "pilot", "development", "calibration")


@dataclass
class Paragraph:
    idx: int
    title: str
    text: str
    is_supporting: bool


@dataclass
class SubQuestion:
    position: int
    source_id: str
    question: str
    answer: str
    paragraph_support_idx: int | None


@dataclass
class Example:
    id: str
    question: str
    answer: str
    answer_aliases: list[str]
    answerable: bool
    paragraphs: list[Paragraph]
    decomposition: list[SubQuestion]

    @property
    def shape(self) -> str:
        return self.id.split("__", 1)[0]

    def gold_support_idxs(self) -> list[int]:
        return [paragraph.idx for paragraph in self.paragraphs if paragraph.is_supporting]

    def inference_view(self) -> dict[str, Any]:
        """Fields the reader and retriever are allowed to see during normal inference."""
        return {
            "id": self.id,
            "question": self.question,
            "paragraphs": [
                {"idx": paragraph.idx, "title": paragraph.title, "text": paragraph.text}
                for paragraph in self.paragraphs
            ],
            "subquestions": [step.question for step in self.decomposition],
        }


@dataclass
class EligibleRef:
    id: str
    source: str
    answer_type: str
    normalized_question: str
    support_hashes: tuple[str, ...]
    shape: str
    dependency: str


@dataclass
class ScanNote:
    reasons: Counter = field(default_factory=Counter)
    n_read: int = 0
    duplicate_ids: list[str] = field(default_factory=list)


def answer_type(answer: str) -> str:
    """Operational stratum for split balance. It is not a linguistic annotation."""
    text = (answer or "").strip()
    lowered = text.lower()
    if lowered in {"yes", "no"}:
        return "yes_no"
    if MONTH_PATTERN.search(text) or re.fullmatch(r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}", text):
        return "date"
    if YEAR_PATTERN.fullmatch(text):
        return "year"
    if NUMBER_PATTERN.fullmatch(text):
        return "number"
    return "other"


def dependency_pattern(example: Example) -> str:
    parts = []
    for step in example.decomposition:
        refs = placeholder_ids(step.question)
        parts.append(f"{step.position}:" + ("+".join(str(ref) for ref in refs) if refs else "-"))
    return "|".join(parts)


def _support_hash(paragraph: Paragraph) -> str:
    payload = normalize_answer(paragraph.title) + "\n" + normalize_answer(paragraph.text)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def parse_example(obj: dict[str, Any]) -> Example:
    missing = [key for key in ("id", "paragraphs", "question", "question_decomposition", "answer", "answerable") if key not in obj]
    if missing:
        raise ValueError(f"Example is missing fields: {missing}")
    paragraphs = []
    for position, paragraph in enumerate(obj["paragraphs"]):
        paragraphs.append(
            Paragraph(
                idx=int(paragraph.get("idx", position)),
                title=str(paragraph.get("title") or ""),
                text=str(paragraph.get("paragraph_text") or paragraph.get("text") or ""),
                is_supporting=bool(paragraph.get("is_supporting", False)),
            )
        )
    decomposition = []
    for position, step in enumerate(obj["question_decomposition"], start=1):
        support_idx = step.get("paragraph_support_idx")
        decomposition.append(
            SubQuestion(
                position=position,
                source_id=str(step.get("id", position)),
                question=str(step.get("question") or ""),
                answer=str(step.get("answer") or ""),
                paragraph_support_idx=None if support_idx is None else int(support_idx),
            )
        )
    aliases = obj.get("answer_aliases") or []
    return Example(
        id=str(obj["id"]),
        question=str(obj["question"]),
        answer=str(obj.get("answer") or ""),
        answer_aliases=[str(alias) for alias in aliases if alias],
        answerable=bool(obj["answerable"]),
        paragraphs=paragraphs,
        decomposition=decomposition,
    )


def iter_examples(path: Path) -> Iterator[Example]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield parse_example(json.loads(line))
            except (json.JSONDecodeError, ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc


def load_examples_by_ids(path: Path, wanted: set[str]) -> dict[str, Example]:
    found: dict[str, Example] = {}
    if not wanted:
        return found
    for example in iter_examples(path):
        if example.id in wanted:
            found[example.id] = example
            if len(found) == len(wanted):
                break
    missing = wanted - set(found)
    if missing:
        raise KeyError(f"{path} is missing {len(missing)} requested ids, including {sorted(missing)[:3]}")
    return found


def annotation_issues(example: Example) -> list[str]:
    issues = []
    if not example.answerable:
        issues.append("unanswerable")
    if not example.question.strip():
        issues.append("empty_question")
    if not example.answer.strip():
        issues.append("empty_final_answer")
    idxs = [paragraph.idx for paragraph in example.paragraphs]
    if len(idxs) != len(set(idxs)):
        issues.append("duplicate_paragraph_idx")
    if idxs != list(range(len(idxs))):
        issues.append("paragraph_idx_not_positional")
    supporting = set(example.gold_support_idxs())
    declared = []
    for step in example.decomposition:
        if not step.question.strip():
            issues.append("empty_subquestion")
        if not step.answer.strip():
            issues.append("empty_intermediate_answer")
        if step.paragraph_support_idx is None:
            issues.append("missing_support_idx")
        elif step.paragraph_support_idx not in idxs:
            issues.append("support_idx_out_of_range")
        else:
            declared.append(step.paragraph_support_idx)
            paragraph = next(item for item in example.paragraphs if item.idx == step.paragraph_support_idx)
            if not paragraph.is_supporting:
                issues.append("support_idx_not_flagged")
        for ref in placeholder_ids(step.question):
            if ref < 1 or ref > len(example.decomposition):
                issues.append("placeholder_out_of_range")
            elif ref >= step.position:
                issues.append("non_prior_placeholder")
    if declared and set(declared) != supporting:
        issues.append("support_set_mismatch")
    if len(example.decomposition) != len(supporting) and "support_set_mismatch" not in issues:
        issues.append("hop_support_count_mismatch")
    return issues


def eligibility_reason(example: Example) -> str | None:
    """Return None when the example is in the primary 2-hop sequential pool.

    The rule is intentionally stricter than 'id starts with 2hop'. The second
    sub-question must depend on the first, and the annotated support indices
    must agree with the supporting-paragraph flags.
    """
    issues = set(annotation_issues(example))
    if "unanswerable" in issues:
        return "unanswerable"
    if len(example.decomposition) != 2 or example.shape != "2hop":
        return f"not_2hop:{example.shape or 'unknown'}"
    if dependency_pattern(example) != "1:-|2:1":
        return f"dependency:{dependency_pattern(example) or 'none'}"
    blocking = issues & {
        "empty_final_answer",
        "empty_subquestion",
        "empty_intermediate_answer",
        "missing_support_idx",
        "support_idx_out_of_range",
        "support_idx_not_flagged",
        "support_set_mismatch",
        "placeholder_out_of_range",
        "non_prior_placeholder",
        "duplicate_paragraph_idx",
    }
    if blocking:
        return "annotation:" + ",".join(sorted(blocking))
    if len(set(example.gold_support_idxs())) != 2:
        return "support_count_not_two"
    return None


def scan_split(path: Path, source: str) -> tuple[list[EligibleRef], dict[str, Any]]:
    seen = set()
    eligible: list[EligibleRef] = []
    reasons: Counter = Counter()
    shapes = Counter()
    dependencies = Counter()
    answer_types = Counter()
    issues = Counter()
    n_aliases = 0
    n_answerable = 0
    question_chars = []
    paragraph_chars = []
    n_paragraphs = []
    n_supporting = []
    answer_tokens = []
    hop_answer_tokens = []
    question_support_recall = []
    intermediate_in_support = []
    final_in_any_support = []
    relation_counter = Counter()
    render_modes = Counter()
    eligible_render_modes = Counter()
    n_duplicate = 0
    n_read = 0

    for example in iter_examples(path):
        n_read += 1
        if example.id in seen:
            n_duplicate += 1
            continue
        seen.add(example.id)
        shapes[example.shape] += 1
        dependencies[dependency_pattern(example)] += 1
        if example.answerable:
            n_answerable += 1
        if example.answer_aliases:
            n_aliases += 1
        for issue in set(annotation_issues(example)):
            issues[issue] += 1
        reason = eligibility_reason(example)
        reasons[reason or "eligible"] += 1
        answer_types[answer_type(example.answer)] += 1
        question_chars.append(len(example.question))
        n_paragraphs.append(len(example.paragraphs))
        n_supporting.append(len(example.gold_support_idxs()))
        paragraph_chars.extend(len(paragraph.text) for paragraph in example.paragraphs)
        answer_tokens.append(len(get_tokens(example.answer)))
        supporting = {paragraph.idx: paragraph for paragraph in example.paragraphs if paragraph.is_supporting}
        if supporting:
            recalls = [
                token_recall(example.question, paragraph.title + "\n" + paragraph.text) for paragraph in supporting.values()
            ]
            question_support_recall.append(sum(recalls) / len(recalls))
            final_in_any_support.append(
                int(any(contains_token_span(example.answer, paragraph.text) for paragraph in supporting.values()))
            )
        for step in example.decomposition:
            hop_answer_tokens.append(len(get_tokens(step.answer)))
            relation = _relation_label(step.question)
            if relation:
                relation_counter[relation] += 1
                render_modes["relation"] += 1
                if reason is None:
                    eligible_render_modes["relation"] += 1
            else:
                render_modes["passthrough"] += 1
                if reason is None:
                    eligible_render_modes["passthrough"] += 1
            if step.paragraph_support_idx in supporting and step.answer:
                paragraph = supporting[step.paragraph_support_idx]
                intermediate_in_support.append(int(contains_token_span(step.answer, paragraph.text)))
        if reason is None:
            hashes = tuple(sorted(_support_hash(paragraph) for paragraph in example.paragraphs if paragraph.is_supporting))
            eligible.append(
                EligibleRef(
                    id=example.id,
                    source=source,
                    answer_type=answer_type(example.answer),
                    normalized_question=normalize_answer(example.question),
                    support_hashes=hashes,
                    shape=example.shape,
                    dependency=dependency_pattern(example),
                )
            )

    stats = {
        "source": source,
        "path": str(path),
        "n_read": n_read,
        "n_unique": len(seen),
        "n_duplicate_ids": n_duplicate,
        "n_answerable": n_answerable,
        "n_with_final_aliases": n_aliases,
        "n_eligible": len(eligible),
        "shapes": dict(shapes),
        "dependencies": dict(dependencies),
        "answer_types_all": dict(answer_types),
        "eligibility_funnel": dict(reasons),
        "annotation_issues": dict(issues),
        "question_chars": _numeric_summary(question_chars),
        "paragraph_chars": _numeric_summary(paragraph_chars),
        "paragraphs_per_question": _numeric_summary(n_paragraphs),
        "supporting_per_question": _numeric_summary(n_supporting),
        "final_answer_tokens": _numeric_summary(answer_tokens),
        "intermediate_answer_tokens": _numeric_summary(hop_answer_tokens),
        "mean_question_token_recall_in_support": _mean(question_support_recall),
        "fraction_final_answer_span_in_support": _mean(final_in_any_support),
        "fraction_intermediate_answer_span_in_own_support": _mean(intermediate_in_support),
        "n_intermediate_span_checks": len(intermediate_in_support),
        "top_relations": relation_counter.most_common(25),
        "render_modes": dict(render_modes),
        "eligible_render_modes": dict(eligible_render_modes),
        "answer_type_eligible": dict(Counter(ref.answer_type for ref in eligible)),
    }
    return eligible, stats


def _relation_label(raw_question: str) -> str | None:
    match = re.match(r"^(?P<subject>.+?)\s*>>\s*(?P<relation>.+?)\s*$", raw_question or "")
    if not match:
        return None
    return match.group("relation").strip().lower()


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _numeric_summary(values: list[int | float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "min": None, "p50": None, "p90": None, "max": None}
    ordered = sorted(float(value) for value in values)
    def quantile(q: float) -> float:
        index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
        return ordered[index]
    return {
        "n": len(ordered),
        "mean": float(sum(ordered) / len(ordered)),
        "min": ordered[0],
        "p50": quantile(0.5),
        "p90": quantile(0.9),
        "max": ordered[-1],
    }


def stratified_partition(refs: list[EligibleRef], sizes: dict[str, int], seed: int) -> dict[str, list[EligibleRef]]:
    """Draw each split in proportion to the eligible answer-type distribution.

    Largest-remainder quotas are computed inside each answer type. A greedy
    round-robin over types can lock a small split onto only some types; that
    failure mode showed up in an unreleased first draw of the pilot and is
    covered by a regression test.
    """
    if sum(sizes.values()) > len(refs):
        raise ValueError(f"Requested {sum(sizes.values())} questions but only {len(refs)} are eligible.")
    rng = np.random.default_rng(seed)
    groups: dict[str, list[EligibleRef]] = defaultdict(list)
    for ref in refs:
        groups[ref.answer_type].append(ref)
    for key in groups:
        order = rng.permutation(len(groups[key]))
        groups[key] = [groups[key][int(index)] for index in order]
    keys = sorted(groups)
    population = len(refs)
    assigned_counts = {name: {key: 0 for key in keys} for name in sizes}
    remainders: list[tuple[float, str, str]] = []
    for key in keys:
        for name, size in sizes.items():
            raw = len(groups[key]) * size / population
            assigned_counts[name][key] = int(np.floor(raw))
            remainders.append((raw - assigned_counts[name][key], name, key))
    remaining_slots = {name: sizes[name] - sum(assigned_counts[name].values()) for name in sizes}
    capacity = {
        key: len(groups[key]) - sum(assigned_counts[name][key] for name in sizes)
        for key in keys
    }
    for _fraction, name, key in sorted(remainders, key=lambda item: (-item[0], item[1], item[2])):
        if remaining_slots[name] <= 0 or capacity[key] <= 0:
            continue
        assigned_counts[name][key] += 1
        remaining_slots[name] -= 1
        capacity[key] -= 1
    for name in sizes:
        while remaining_slots[name] > 0:
            key = next((candidate for candidate in keys if capacity[candidate] > 0), None)
            if key is None:
                raise ValueError(f"Could not fill split {name}.")
            assigned_counts[name][key] += 1
            remaining_slots[name] -= 1
            capacity[key] -= 1
    assigned: dict[str, list[EligibleRef]] = {name: [] for name in sizes}
    for key in keys:
        cursor = 0
        for name in sizes:
            take = assigned_counts[name][key]
            assigned[name].extend(groups[key][cursor : cursor + take])
            cursor += take
        if sum(assigned_counts[name][key] for name in sizes) > len(groups[key]):
            raise RuntimeError(f"Over-allocated answer type {key}.")
    for name, size in sizes.items():
        if len(assigned[name]) != size:
            raise RuntimeError(f"{name} has {len(assigned[name])} items, expected {size}.")
    return assigned


def resolve_question_collisions(
    assigned: dict[str, list[EligibleRef]],
    pools: dict[str, list[EligibleRef]],
    targets: dict[str, int],
) -> tuple[dict[str, list[EligibleRef]], list[dict[str, str]]]:
    """Drop exact normalized-question collisions and refill from the same source pool.

    Retention priority is evaluation, pilot, development, then calibration.
    """
    kept: dict[str, list[EligibleRef]] = {name: [] for name in targets}
    owner: dict[str, str] = {}
    replacements = []
    used_ids = set()
    for name in SPLIT_PRIORITY:
        if name not in assigned:
            continue
        for ref in assigned[name]:
            previous = owner.get(ref.normalized_question)
            if previous is not None:
                replacements.append(
                    {"dropped_id": ref.id, "dropped_from": name, "kept_id": previous, "reason": "normalized_question"}
                )
                continue
            owner[ref.normalized_question] = ref.id
            kept[name].append(ref)
            used_ids.add(ref.id)
    for name in targets:
        source = kept[name][0].source if kept[name] else assigned[name][0].source
        pool = [ref for ref in pools[source] if ref.id not in used_ids and ref.normalized_question not in owner]
        by_type: dict[str, list[EligibleRef]] = defaultdict(list)
        for ref in pool:
            by_type[ref.answer_type].append(ref)
        while len(kept[name]) < targets[name]:
            deficits = Counter(ref.answer_type for ref in assigned[name]) - Counter(ref.answer_type for ref in kept[name])
            stratum = None
            for candidate, count in deficits.most_common():
                if count > 0 and by_type[candidate]:
                    stratum = candidate
                    break
            if stratum is None:
                stratum = next((key for key, values in by_type.items() if values), None)
            if stratum is None:
                raise ValueError(f"Not enough unused questions to refill {name} after collision removal.")
            ref = by_type[stratum].pop(0)
            owner[ref.normalized_question] = ref.id
            used_ids.add(ref.id)
            kept[name].append(ref)
            replacements.append({"added_id": ref.id, "added_to": name, "reason": "refill"})
    return kept, replacements


def audit_selected(selected: dict[str, list[EligibleRef]]) -> dict[str, Any]:
    ids = []
    for name, refs in selected.items():
        ids.extend(ref.id for ref in refs)
    id_counts = Counter(ids)
    duplicate_ids = sorted(item for item, count in id_counts.items() if count > 1)
    questions = []
    for name, refs in selected.items():
        for ref in refs:
            questions.append((name, ref))
    exact_cross = []
    jaccard_cross = []
    token_sets = {ref.id: set(ref.normalized_question.split()) for refs in selected.values() for ref in refs}
    for index, (left_name, left) in enumerate(questions):
        for right_name, right in questions[index + 1 :]:
            if left_name == right_name:
                continue
            if left.normalized_question == right.normalized_question:
                exact_cross.append({"a": left.id, "b": right.id, "splits": [left_name, right_name]})
            left_tokens = token_sets[left.id]
            right_tokens = token_sets[right.id]
            union = left_tokens | right_tokens
            if not union:
                continue
            score = len(left_tokens & right_tokens) / len(union)
            if score >= 0.8:
                jaccard_cross.append(
                    {"a": left.id, "b": right.id, "splits": [left_name, right_name], "jaccard": round(score, 3)}
                )
    hash_to_splits = defaultdict(set)
    for name, refs in selected.items():
        for ref in refs:
            for digest in ref.support_hashes:
                hash_to_splits[digest].add(name)
    shared_support = {digest: sorted(names) for digest, names in hash_to_splits.items() if len(names) > 1}
    cross_source = [item for item in shared_support.values() if "evaluation" in item and len(item) > 1]
    return {
        "duplicate_ids": duplicate_ids,
        "exact_normalized_question_overlaps": exact_cross,
        "high_jaccard_question_pairs": jaccard_cross[:50],
        "n_high_jaccard_question_pairs": len(jaccard_cross),
        "n_support_hashes_shared_across_splits": len(shared_support),
        "n_support_hashes_shared_with_evaluation": len(cross_source),
        "split_sizes": {name: len(refs) for name, refs in selected.items()},
        "answer_types": {name: dict(Counter(ref.answer_type for ref in refs)) for name, refs in selected.items()},
    }


def build_manifest(
    train_refs: list[EligibleRef],
    validation_refs: list[EligibleRef],
    sizes: dict[str, int],
    seed: int,
    dataset: dict[str, Any],
) -> dict[str, Any]:
    train_sizes = {name: sizes[name] for name in ("pilot", "calibration", "development")}
    train_assigned = stratified_partition(train_refs, train_sizes, seed)
    validation_assigned = stratified_partition(validation_refs, {"evaluation": sizes["evaluation"]}, seed + 1)
    assigned = {**train_assigned, **validation_assigned}
    pools = {"train": train_refs, "validation": validation_refs}
    selected, replacements = resolve_question_collisions(assigned, pools, sizes)
    audit = audit_selected(selected)
    if audit["duplicate_ids"] or audit["exact_normalized_question_overlaps"]:
        raise RuntimeError(f"Split audit failed: {audit['duplicate_ids'][:5]} {audit['exact_normalized_question_overlaps'][:5]}")
    manifest = {
        "manifest_version": 1,
        "seed": seed,
        "dataset": dataset,
        "eligibility": {
            "task": "answerable_2hop_sequential",
            "dependency_pattern": "1:-|2:1",
            "answerable_only": True,
            "support_flags_must_match_decomposition": True,
        },
        "sizes": sizes,
        "collision_log": replacements,
        "audit": audit,
        "splits": {
            name: {
                "source": "validation" if name == "evaluation" else "train",
                "ids": [ref.id for ref in selected[name]],
            }
            for name in ("pilot", "calibration", "development", "evaluation")
        },
    }
    return manifest


def representative_examples(examples: Iterable[Example], limit_per_type: int = 1) -> list[dict[str, Any]]:
    chosen = []
    seen_types = Counter()
    for example in examples:
        label = answer_type(example.answer)
        if seen_types[label] >= limit_per_type:
            continue
        seen_types[label] += 1
        supporting = [paragraph for paragraph in example.paragraphs if paragraph.is_supporting]
        distractor = next((paragraph for paragraph in example.paragraphs if not paragraph.is_supporting), None)
        chosen.append(
            {
                "id": example.id,
                "answer_type_heuristic": label,
                "question": example.question,
                "answer": example.answer,
                "answer_aliases": example.answer_aliases,
                "decomposition": [
                    {
                        "position": step.position,
                        "raw_question": step.question,
                        "rendered_question": render_decomposition(step.question),
                        "annotated_answer": step.answer,
                        "paragraph_support_idx": step.paragraph_support_idx,
                        "answer_is_token_span_of_support": _span_for_step(example, step),
                    }
                    for step in example.decomposition
                ],
                "supporting_paragraphs": [_paragraph_brief(paragraph) for paragraph in supporting],
                "one_distractor": None if distractor is None else _paragraph_brief(distractor),
            }
        )
    return chosen


def _span_for_step(example: Example, step: SubQuestion) -> bool | None:
    paragraph = next((item for item in example.paragraphs if item.idx == step.paragraph_support_idx), None)
    if paragraph is None:
        return None
    return contains_token_span(step.answer, paragraph.text)


def _paragraph_brief(paragraph: Paragraph, limit: int = 1200) -> dict[str, Any]:
    text = paragraph.text
    return {
        "idx": paragraph.idx,
        "title": paragraph.title,
        "is_supporting": paragraph.is_supporting,
        "n_chars": len(text),
        "text": text if len(text) <= limit else text[:limit] + " …",
    }


def assert_inference_view_has_no_labels(example: Example) -> None:
    view = example.inference_view()
    encoded = json.dumps(view)
    if "is_supporting" in encoded or "answer_aliases" in encoded or "paragraph_support_idx" in encoded:
        raise AssertionError("Inference view contains annotation field names.")
    for step in example.decomposition:
        if f'"answer": "{step.answer}"' in encoded:
            raise AssertionError("Inference view contains a serialized gold answer field.")
