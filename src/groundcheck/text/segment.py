"""Sentence segmentation with pysbd and a clean regex fallback."""

from __future__ import annotations

import re
import warnings

with warnings.catch_warnings():
    warnings.simplefilter("ignore", SyntaxWarning)
    import pysbd  # type: ignore[import-untyped]

_SEGMENTER = pysbd.Segmenter(language="en", clean=False)

_ABBREV_PROTECTIONS = (
    ("Dr.", "Dr<DOT>"),
    ("Mr.", "Mr<DOT>"),
    ("Mrs.", "Mrs<DOT>"),
    ("Ms.", "Ms<DOT>"),
    ("Prof.", "Prof<DOT>"),
    ("Inc.", "Inc<DOT>"),
    ("Ltd.", "Ltd<DOT>"),
    ("Rs.", "Rs<DOT>"),
    ("e.g.", "e<DOT>g<DOT>"),
    ("i.e.", "i<DOT>e<DOT>"),
    ("U.S.", "U<DOT>S<DOT>"),
    ("No.", "No<DOT>"),
)

_REGEX_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def split_sentences(text: str, method: str = "pysbd") -> list[str]:
    """Split text into cleaned non-empty sentences."""
    cleaned = text.strip()
    if not cleaned:
        return []

    if method == "regex":
        return _split_regex(cleaned)

    raw_sentences = _SEGMENTER.segment(cleaned)
    sentences = [s.strip() for s in raw_sentences if s and s.strip()]
    if sentences:
        return sentences
    return _split_regex(cleaned)


def _split_regex(text: str) -> list[str]:
    protected = text
    for src, placeholder in _ABBREV_PROTECTIONS:
        protected = protected.replace(src, placeholder)

    parts = _REGEX_SPLIT.split(protected)
    out: list[str] = []
    for part in parts:
        restored = part
        for src, placeholder in _ABBREV_PROTECTIONS:
            restored = restored.replace(placeholder, src)
        restored = restored.strip()
        if restored:
            out.append(restored)
    return out
