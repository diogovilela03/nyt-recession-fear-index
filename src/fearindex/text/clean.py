"""Light text cleanup (PLAN.md 1.3): strip HTML and URLs, remove boilerplate, normalise unicode
and whitespace. Deliberately no lowercasing or punctuation stripping — every model receives the
same text, and casing/punctuation carry signal for the transformer models.
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Iterable

TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>]*)?/?>")  # real tags only, not "<3% >"
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
SPACE_RE = re.compile(r"\s+")
TERMINAL_PUNCT = (".", "!", "?", ":", ";", "…")


def clean_text(value: str | None, boilerplate: Iterable[re.Pattern[str]] = ()) -> str:
    """Return a cleaned copy of `value` ('' for None)."""
    if not value:
        return ""
    text = html.unescape(value)
    text = TAG_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = unicodedata.normalize("NFKC", text)
    for pattern in boilerplate:
        text = pattern.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


def join_headline_abstract(headline: str, abstract: str) -> str:
    """Model input: 'Headline. Abstract' (no separator added when the headline already ends a
    sentence; the abstract is dropped when it merely repeats the headline)."""
    if not abstract or abstract == headline:
        return headline
    if not headline:
        return abstract
    sep = " " if headline.endswith(TERMINAL_PUNCT) else ". "
    return f"{headline}{sep}{abstract}"


def compile_patterns(patterns: Iterable[str]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p) for p in patterns)
