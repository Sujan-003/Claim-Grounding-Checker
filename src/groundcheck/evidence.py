"""Evidence unit construction from source passages.

Each source is segmented into sentences, producing single-sentence units plus
sliding windows (default 2 sentences) so claims spanning adjacent sentences match.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from groundcheck.schemas import EvidenceUnit
from groundcheck.text.segment import split_sentences


def build_evidence_units(
    sources: Mapping[str, str] | Sequence[tuple[str, str]] | Sequence[str],
    *,
    window_size: int = 2,
    sentence_splitter: str = "pysbd",
) -> list[EvidenceUnit]:
    """Build single-sentence and sliding-window EvidenceUnit objects from source passages."""
    if isinstance(sources, Mapping):
        items = list(sources.items())
    elif sources and isinstance(sources[0], str):
        items = [(f"src{i}", str(text)) for i, text in enumerate(sources)]
    else:
        items = [(str(sid), str(text)) for sid, text in sources]  # type: ignore[misc]

    units: list[EvidenceUnit] = []
    for source_id, text in items:
        sentences = split_sentences(text, method=sentence_splitter)
        if not sentences:
            continue

        # Single-sentence units
        for idx, sent in enumerate(sentences):
            units.append(
                EvidenceUnit(
                    unit_id=f"{source_id}::s{idx}",
                    source_id=source_id,
                    sentence_indices=[idx],
                    text=sent,
                )
            )

        # Sliding-window units (2..window_size)
        for win in range(2, window_size + 1):
            if len(sentences) < win:
                continue
            for start in range(len(sentences) - win + 1):
                indices = list(range(start, start + win))
                idx_label = "-".join(str(i) for i in indices)
                joined = " ".join(sentences[i] for i in indices)
                units.append(
                    EvidenceUnit(
                        unit_id=f"{source_id}::s{idx_label}",
                        source_id=source_id,
                        sentence_indices=indices,
                        text=joined,
                    )
                )

    return units
