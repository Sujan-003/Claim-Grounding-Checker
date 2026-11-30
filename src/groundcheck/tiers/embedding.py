"""Tier 2: Semantic embedding cosine-similarity tier.

Uses max cosine similarity between the claim and evidence units:
- >= t_emb_high -> SUPPORTED
- <= t_emb_low  -> UNSUPPORTED (no_evidence_found)
- otherwise     -> ABSTAIN
Never emits CONTRADICTED (cosine similarity cannot detect polarity/value conflicts).
"""

from __future__ import annotations

from groundcheck.schemas import Claim, TierOutcome, Verdict
from groundcheck.tiers.base import EvidenceIndex, Tier, TierContext


class EmbeddingTier(Tier):
    """Cheap Tier 2 checking semantic cosine similarity against top retrieved evidence."""

    name = "embedding"

    def decide(
        self,
        claim: Claim,
        evidence_index: EvidenceIndex,
        context: TierContext,
    ) -> TierOutcome:
        cfg = context.config
        ranked = context.ensure_retrieval(claim, evidence_index)

        if not ranked:
            return TierOutcome.decided(
                tier_name=self.name,
                verdict=Verdict.UNSUPPORTED,
                evidence_ids=[],
                score=0.0,
                scores={"embedding_max_sim": 0.0},
                reason="no_evidence_found",
            )

        best_unit, max_sim = ranked[0]
        scores = {"embedding_max_sim": round(max_sim, 4)}

        if max_sim >= cfg.tiers.embedding.t_emb_high:
            return TierOutcome.decided(
                tier_name=self.name,
                verdict=Verdict.SUPPORTED,
                evidence_ids=[best_unit.unit_id],
                score=max_sim,
                scores=scores,
                reason=(
                    f"Max embedding similarity {max_sim:.3f} >= t_emb_high "
                    f"({cfg.tiers.embedding.t_emb_high:.2f})."
                ),
            )

        if max_sim <= cfg.tiers.embedding.t_emb_low:
            return TierOutcome.decided(
                tier_name=self.name,
                verdict=Verdict.UNSUPPORTED,
                evidence_ids=[],
                score=max_sim,
                scores=scores,
                reason="no_evidence_found",
            )

        return TierOutcome.abstain(
            tier_name=self.name,
            scores=scores,
            evidence_ids=[best_unit.unit_id],
            reason=(
                f"Max embedding similarity {max_sim:.3f} in uncertain band "
                f"({cfg.tiers.embedding.t_emb_low:.2f}, {cfg.tiers.embedding.t_emb_high:.2f}); escalating."
            ),
        )
