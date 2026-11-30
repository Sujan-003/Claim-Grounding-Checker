"""Pluggable Tier interface, EvidenceIndex, and shared TierContext."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from groundcheck.config import GroundCheckConfig
from groundcheck.embeddings import Embedder, cosine_similarities, populate_unit_embeddings
from groundcheck.schemas import Claim, EvidenceUnit, TierOutcome


class EvidenceIndex:
    """In-memory vector + text index over EvidenceUnits for one grounding check."""

    def __init__(self, units: list[EvidenceUnit], embedder: Embedder) -> None:
        self.units = populate_unit_embeddings(list(units), embedder)
        self.embedder = embedder
        self.unit_by_id = {u.unit_id: u for u in self.units}
        if self.units:
            self.matrix = np.asarray([u.embedding for u in self.units], dtype=np.float32)
        else:
            self.matrix = np.zeros((0, 0), dtype=np.float32)

    def retrieve(
        self,
        claim_text: str,
        *,
        top_k: int = 5,
        claim_embedding: np.ndarray | None = None,
    ) -> tuple[np.ndarray, list[tuple[EvidenceUnit, float]]]:
        """Return (claim_embedding, [(EvidenceUnit, similarity), ...]) sorted descending."""
        if claim_embedding is None:
            claim_embedding = self.embedder.embed([claim_text])[0]
        if not self.units:
            return claim_embedding, []

        sims = cosine_similarities(claim_embedding, self.matrix)
        order = np.argsort(-sims)[:top_k]
        ranked = [(self.units[int(idx)], float(sims[int(idx)])) for idx in order]
        return claim_embedding, ranked


@dataclass
class TierContext:
    """Per-claim shared state carried across cascade tiers."""

    config: GroundCheckConfig
    claim_embedding: np.ndarray | None = None
    top_k_evidence: list[tuple[EvidenceUnit, float]] | None = None
    debug_records: list[dict[str, Any]] = field(default_factory=list)

    def ensure_retrieval(
        self,
        claim: Claim,
        evidence_index: EvidenceIndex,
    ) -> list[tuple[EvidenceUnit, float]]:
        """Compute claim embedding and top-k evidence once and reuse across tiers."""
        if self.top_k_evidence is None:
            vec, ranked = evidence_index.retrieve(
                claim.text,
                top_k=self.config.evidence.top_k,
                claim_embedding=self.claim_embedding,
            )
            self.claim_embedding = vec
            self.top_k_evidence = ranked
        return self.top_k_evidence


class Tier(ABC):
    """Unified interface implemented by every tier in the GroundCheck cascade."""

    name: str

    @abstractmethod
    def decide(
        self,
        claim: Claim,
        evidence_index: EvidenceIndex,
        context: TierContext,
    ) -> TierOutcome:
        """Evaluate a claim and return either DECIDED or ABSTAIN."""
