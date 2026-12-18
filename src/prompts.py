"""Reader prompts and the decomposition rendering.

MuSiQue-Ans v1.0 stores each sub-question as a shorthand relation, for example
``Green >> performer`` or ``#1 >> spouse``, not as a crowdworker-authored
natural-language question. ``RENDER_VERSION`` is a deterministic rendering of
that shorthand. It does not add annotated answers. Placeholder substitution is
applied after rendering and is the caller's responsibility.
"""

from __future__ import annotations

import re
from typing import Iterable, Mapping

from src.passages import format_passage

PROMPT_VERSION = "reader_v1"
RENDER_VERSION = "for_subject_v1"

ABSTAIN_STRING = "insufficient evidence"

SYSTEM_PROMPT = (
    "You answer a question using only the passages below. "
    "Reply with the short answer and nothing else. "
    "Do not explain. "
    "If the passages do not contain the answer, reply exactly: insufficient evidence"
)

SYSTEM_PROMPT_V2 = (
    "Answer the question using only the supplied passages.\n"
    "Extract the shortest entity name, date, number, or other value that directly answers the question.\n"
    "Return only that value.\n"
    "Do not repeat the question, add explanatory text, include alternative names, or provide additional information unless required to answer the question.\n"
    f"If the answer cannot be established from the passages, return exactly: {ABSTAIN_STRING}"
)

# Same instructions as reader_v2, except the abstention line is replaced by a
# best-effort instruction. Frozen before the Phase 3 prompt comparison.
SYSTEM_PROMPT_V2_BEST_EFFORT = (
    "Answer the question using only the supplied passages.\n"
    "Extract the shortest entity name, date, number, or other value that directly answers the question.\n"
    "Return only that value.\n"
    "Do not repeat the question, add explanatory text, include alternative names, or provide additional information unless required to answer the question.\n"
    "If the passages do not establish the answer with certainty, return the most plausible short answer supported by the available evidence."
)

SYSTEM_PROMPTS = {
    "reader_v1": SYSTEM_PROMPT,
    "reader_v2": SYSTEM_PROMPT_V2,
    "reader_v2_best_effort": SYSTEM_PROMPT_V2_BEST_EFFORT,
}

_RELATION = re.compile(r"^(?P<subject>.+?)\s*>>\s*(?P<relation>.+?)\s*$")
_PLACEHOLDER = re.compile(r"#(\d+)\b")


def render_decomposition(raw_question: str) -> str:
    """Render one supplied decomposition step as a question.

    Relation steps become ``For "{subject}", identify the following: {relation}.``
    Anything else is returned unchanged, aside from trimming whitespace.
    """
    text = (raw_question or "").strip()
    match = _RELATION.match(text)
    if not match:
        return text
    subject = match.group("subject").strip().replace('"', "'")
    relation = match.group("relation").strip()
    return f'For "{subject}", identify the following: {relation}.'


def placeholder_ids(text: str) -> list[int]:
    return [int(value) for value in _PLACEHOLDER.findall(text or "")]


def substitute_placeholders(text: str, answers_by_step: Mapping[int, str]) -> str:
    """Replace ``#1``, ``#2``, ... using 1-based decomposition positions.

    The replacement is literal. ``#1`` does not match the start of ``#10``.
    Missing placeholders raise ``KeyError``.
    """

    def replace(match: re.Match[str]) -> str:
        step = int(match.group(1))
        if step not in answers_by_step:
            raise KeyError(f"No answer is available for placeholder #{step}.")
        return str(answers_by_step[step])

    return _PLACEHOLDER.sub(replace, text or "")


def resolve_subquestion(raw_question: str, answers_by_step: Mapping[int, str] | None = None) -> str:
    """Render a decomposition step, then substitute any available answers."""
    rendered = render_decomposition(raw_question)
    if not answers_by_step:
        return rendered
    return substitute_placeholders(rendered, answers_by_step)


def build_messages(
    question: str,
    passages: Iterable[Mapping[str, str]],
    prompt_version: str = PROMPT_VERSION,
) -> list[dict[str, str]]:
    system = SYSTEM_PROMPTS[prompt_version]
    blocks = []
    for rank, passage in enumerate(passages, start=1):
        body = format_passage(passage["title"], passage["text"])
        blocks.append(f"[{rank}] {body}")
    joined = "\n\n".join(blocks) if blocks else "[no passages]"
    user = f"Passages:\n{joined}\n\nQuestion: {question.strip()}\n\nAnswer:"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def logical_prompt(
    question: str,
    passages: Iterable[Mapping[str, str]],
    prompt_version: str = PROMPT_VERSION,
) -> str:
    """Stable text used to hash a reader request before chat templating."""
    system = SYSTEM_PROMPTS[prompt_version]
    parts = [f"prompt={prompt_version}", f"render={RENDER_VERSION}", f"system={system}"]
    for message in build_messages(question, passages, prompt_version):
        parts.append(f"{message['role']}:\n{message['content']}")
    return "\n\n".join(parts)
