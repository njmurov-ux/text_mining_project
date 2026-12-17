"""Shared passage formatting.

Titles are prepended in the same way for BM25, dense retrieval, and the reader.
"""

from __future__ import annotations


def format_passage(title: str, text: str) -> str:
    title = (title or "").strip()
    text = (text or "").strip()
    if title:
        return f"Title: {title}\n{text}"
    return text
