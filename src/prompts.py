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


def build_messages(question: str, passages: Iterable[Mapping[str, str]]) -> list[dict[str, str]]:
    blocks = []
    for rank, passage in enumerate(passages, start=1):
        body = format_passage(passage["title"], passage["text"])
        blocks.append(f"[{rank}] {body}")
    joined = "\n\n".join(blocks) if blocks else "[no passages]"
    user = f"Passages:\n{joined}\n\nQuestion: {question.strip()}\n\nAnswer:"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def logical_prompt(question: str, passages: Iterable[Mapping[str, str]]) -> str:
    """Stable text used to hash a reader request before chat templating."""
    parts = [f"prompt={PROMPT_VERSION}", f"render={RENDER_VERSION}", f"system={SYSTEM_PROMPT}"]
    for message in build_messages(question, passages):
        parts.append(f"{message['role']}:\n{message['content']}")
    return "\n\n".join(parts)
