"""Write the dataset description from computed statistics.

Interpretive sentences are tied to measured rates. They are descriptive, not a
claim that a later uncertainty model will succeed.
"""

from __future__ import annotations

from typing import Any


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _rate_comment(rate: float | None, high: str, mid: str, low: str) -> str:
    if rate is None:
        return "The rate could not be computed."
    if rate >= 0.75:
        return high
    if rate >= 0.4:
        return mid
    return low


def render_dataset_analysis(stats: dict[str, Any], manifest: dict[str, Any]) -> str:
    train = stats["train"]
    validation = stats["validation"]
    span_rate = train.get("fraction_intermediate_answer_span_in_own_support")
    overlap = train.get("mean_question_token_recall_in_support")
    audit = manifest["audit"]
    lines = [
        "# Dataset analysis",
        "",
        "This note describes the MuSiQue-Ans files actually scanned for this project and the fixed experimental subsets. It is an input to the design, not a model result.",
        "",
        "## Source",
        "",
        f"- Repository mirror: `{stats['dataset']['repo']}` at revision `{stats['dataset']['revision']}`.",
        "- Official dataset: MuSiQue-Ans v1.0 (Trivedi et al., 2022), answerable questions only. The test split is not used because public test labels are not part of this release.",
        f"- Train file SHA-256: `{stats['dataset']['train_sha256']}`.",
        f"- Validation file SHA-256: `{stats['dataset']['validation_sha256']}`.",
        "",
        "## What the files contain",
        "",
        "Each row has an id, a composed question, a list of about twenty candidate paragraphs with titles and `is_supporting` labels, a question decomposition, a final answer, answer aliases, and an answerable flag. Decomposition steps store a source id, a shorthand question, an annotated answer, and `paragraph_support_idx`.",
        "",
        "Decomposition steps use two surface forms. Some are already natural-language questions, such as `When did #1 die?`. Others are relation shorthand, such as `Green >> performer` or `flag of the #1 >> applies to jurisdiction`. `#1` means the first decomposition step, not the large source id stored on that step. Natural-language steps are left unchanged. Relation steps are rendered with template `for_subject_v1` (`For \"{subject}\", identify the following: {relation}.`) and only then receive placeholder substitution. Both forms are in the representative examples.",
        "",
        f"Across every decomposition step in the train file, {train['render_modes'].get('passthrough', 0)} steps are natural-language passthrough and {train['render_modes'].get('relation', 0)} are relation shorthand. Among eligible two-hop steps only, the counts are {train.get('eligible_render_modes', {}).get('passthrough', 'n/a')} passthrough and {train.get('eligible_render_modes', {}).get('relation', 'n/a')} relation.",
        "",
        "## Eligibility",
        "",
        "The primary pool is answerable two-hop questions whose dependency pattern is exactly `1:-|2:1`: the first sub-question cites no earlier answer, and the second cites `#1`. Annotated support indices must match the supporting-paragraph flags, and both intermediate answers must be non-empty. Independent two-question items, longer chains, and unanswerable items are counted and then excluded.",
        "",
        f"- Train rows read: {train['n_read']}. Unique ids: {train['n_unique']}. Eligible: {train['n_eligible']}.",
        f"- Validation rows read: {validation['n_read']}. Unique ids: {validation['n_unique']}. Eligible: {validation['n_eligible']}.",
        "",
        "### Train eligibility funnel",
        "",
        _counter_table(train["eligibility_funnel"]),
        "",
        "### Validation eligibility funnel",
        "",
        _counter_table(validation["eligibility_funnel"]),
        "",
        "### Reasoning-structure prefixes",
        "",
        "Train:",
        "",
        _counter_table(train["shapes"]),
        "",
        "Validation:",
        "",
        _counter_table(validation["shapes"]),
        "",
        "Dependency strings are recorded in `dataset_statistics.json` under `dependencies`. A pattern such as `1:-|2:-` would be two independent lookups. Those rows are not in the primary pool.",
        "",
        "## Lengths and answer types",
        "",
        f"- Train question length in characters: mean {_fmt(train['question_chars']['mean'], 1)}, median {_fmt(train['question_chars']['p50'], 1)}.",
        f"- Train paragraph length in characters: mean {_fmt(train['paragraph_chars']['mean'], 1)}, median {_fmt(train['paragraph_chars']['p50'], 1)}.",
        f"- Paragraphs per question (train): mean {_fmt(train['paragraphs_per_question']['mean'], 2)}, minimum {train['paragraphs_per_question']['min']}, maximum {train['paragraphs_per_question']['max']}.",
        f"- Supporting paragraphs per question (train): mean {_fmt(train['supporting_per_question']['mean'], 2)}.",
        f"- Final-answer token count (train): mean {_fmt(train['final_answer_tokens']['mean'], 2)}, 90th percentile {_fmt(train['final_answer_tokens']['p90'], 1)}.",
        f"- Rows with a non-empty final-answer alias list: train {train['n_with_final_aliases']} of {train['n_unique']}; validation {validation['n_with_final_aliases']} of {validation['n_unique']}.",
        "",
        "Intermediate answers do not have their own alias lists in this schema. Exact match against a single string will therefore miss some semantically acceptable variants. That is a label-noise risk for the later correctness model, not something an LLM judge will be allowed to silently relabel.",
        "",
        "Heuristic final-answer types in the eligible pools are in the manifest audit. The heuristic separates yes/no, month-bearing dates, four-digit years, other numbers, and everything else. It is used only to keep the subsets from accidentally isolating the rare types.",
        "",
        "## Lexical relationship between answers, questions, and evidence",
        "",
        f"- Mean fraction of composed-question tokens found in a supporting paragraph (train): {_fmt(overlap)}.",
        f"- Fraction of intermediate answers that occur as a normalized token span of their own supporting paragraph (train): {_fmt(span_rate)} over {train['n_intermediate_span_checks']} checks.",
        f"- Fraction of final answers that occur as a token span of any supporting paragraph (train): {_fmt(train['fraction_final_answer_span_in_support'])}.",
        "",
        _rate_comment(
            span_rate,
            "Most intermediate answers are explicit spans of the annotated paragraph. A binary answer-in-evidence feature is informative, and many hop errors, if the reader fails, will not be explained by the answer string being absent.",
            "A substantial minority of intermediate answers are not explicit spans. Lexical overlap will miss paraphrases, so an entailment feature has a concrete job in Phase 3 rather than being redundant with string matching.",
            "Most intermediate answers are not explicit spans of the annotated paragraph. String matching alone will be a weak correctness signal, which strengthens the case for entailment and semantic features, and also raises the chance that exact match itself is a noisy label.",
        ),
        "",
        _rate_comment(
            overlap,
            "Composed questions reuse much of the supporting paragraph's vocabulary, so a lexical retriever has an obvious signal.",
            "Question tokens overlap supporting paragraphs only partially. That is expected for a bridge question, which names the first entity rather than quoting the second paragraph. BM25 can still succeed through a few distinctive names, and dense retrieval is not redundant until the development comparison says so.",
            "Very little of the composed question is copied from the supporting paragraphs. Retrieval will have to rely on a small number of distinctive tokens or on embeddings.",
        ),
        "",
        "The most common relation strings in the train shorthand are:",
        "",
        _pairs_table(train["top_relations"]),
        "",
        "These relation strings are why the reader is not given the raw `>>` line. A template still has to cope with noun relations (`spouse`) and verb-like relations (`distributed by`) without guessing who/what/when.",
        "",
        "## Annotation problems",
        "",
        "Train issue counts, including rows that are not eligible:",
        "",
        _counter_table(train["annotation_issues"]),
        "",
        "Validation issue counts:",
        "",
        _counter_table(validation["annotation_issues"]),
        "",
        "## Fixed subsets",
        "",
        f"Seed `{manifest['seed']}` draws the pilot, calibration, and development subsets from the eligible training pool, and the held-out evaluation subset from the eligible validation pool. Exact normalized-question collisions are removed in favor of evaluation, then pilot, then development, then calibration, and the affected split is refilled from its own pool.",
        "",
        _counter_table(audit["split_sizes"]),
        "",
        f"- Duplicate ids across subsets: {len(audit['duplicate_ids'])}.",
        f"- Exact normalized-question overlaps across subsets: {len(audit['exact_normalized_question_overlaps'])}.",
        f"- Cross-subset question pairs with token Jaccard at least 0.8: {audit['n_high_jaccard_question_pairs']}.",
        f"- Supporting-paragraph hashes that appear in more than one subset: {audit['n_support_hashes_shared_across_splits']}.",
        f"- Of those, hashes that also appear in the held-out evaluation subset: {audit['n_support_hashes_shared_with_evaluation']}.",
        "",
        "Shared supporting paragraphs between train and validation do not make the questions identical, but they can make a retriever or a memorizing reader look more transferable than it is. The held-out subset is still the official validation distribution restricted to the eligible two-hop pattern. It must not be used to choose prompts, retrieval depth, or thresholds.",
        "",
        "Answer-type counts per subset:",
        "",
        _nested_table(audit["answer_types"]),
        "",
        "## Design consequences",
        "",
        "- Retrieval stays inside the supplied candidates. A full Wikipedia index is not required to study these questions, and it would change the task.",
        "- Depth three is large enough to contain both supporting paragraphs in principle, but a single query about the composed question can still miss one hop. That is a reason to compare single-step retrieval with per-hop retrieval before attributing errors to the reader.",
        "- The second-hop query in normal inference substitutes the generated first answer. Retrieval metrics that substitute the annotated bridge are a retriever diagnostic and are labeled as such.",
        "- Final-answer aliases are sparse. Intermediate correctness labels are single-string exact match plus token F1, with a manual review of failures deferred to the error analysis rather than replaced by an automatic judge.",
        "- Representative rendered decompositions are in `artifacts/tables/representative_examples.md`. If the template is a poor fit to the relation list above, it should be changed before the calibration run, and the prompt version must be bumped.",
        "",
    ]
    return "\n".join(lines)


def render_examples(examples: list[dict[str, Any]]) -> str:
    blocks = ["# Representative MuSiQue examples", "", "Gold answers are shown here for inspection. They are not passed to normal inference.", ""]
    for example in examples:
        blocks.append(f"## `{example['id']}` ({example['answer_type_heuristic']})")
        blocks.append("")
        blocks.append(f"Question: {example['question']}")
        blocks.append("")
        blocks.append(f"Annotated final answer: {example['answer']}")
        blocks.append("")
        for step in example["decomposition"]:
            blocks.append(
                f"- Hop {step['position']}: raw `{step['raw_question']}` → rendered `{step['rendered_question']}` → annotated answer `{step['annotated_answer']}` (support idx {step['paragraph_support_idx']}, answer is a token span: {step['answer_is_token_span_of_support']})."
            )
        blocks.append("")
        for paragraph in example["supporting_paragraphs"]:
            blocks.append(f"Supporting paragraph {paragraph['idx']}, title: {paragraph['title']}")
            blocks.append("")
            blocks.append(paragraph["text"])
            blocks.append("")
        if example.get("one_distractor"):
            distractor = example["one_distractor"]
            blocks.append(f"One distractor, title: {distractor['title']}")
            blocks.append("")
            blocks.append(distractor["text"])
            blocks.append("")
    return "\n".join(blocks)


def _counter_table(counter: dict[str, Any]) -> str:
    lines = ["| Item | Count |", "| --- | ---: |"]
    for key, value in sorted(counter.items(), key=lambda item: (-int(item[1]) if _is_int(item[1]) else 0, str(item[0]))):
        lines.append(f"| {key} | {value} |")
    return "\n".join(lines)


def _pairs_table(pairs: list[list[Any] | tuple[Any, Any]]) -> str:
    lines = ["| Relation | Count |", "| --- | ---: |"]
    for relation, count in pairs:
        lines.append(f"| {relation} | {count} |")
    return "\n".join(lines)


def _nested_table(groups: dict[str, dict[str, int]]) -> str:
    types = sorted({key for counts in groups.values() for key in counts})
    header = "| Split | " + " | ".join(types) + " |"
    rule = "| --- | " + " | ".join("---:" for _ in types) + " |"
    lines = [header, rule]
    for name, counts in groups.items():
        lines.append("| " + name + " | " + " | ".join(str(counts.get(label, 0)) for label in types) + " |")
    return "\n".join(lines)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)
