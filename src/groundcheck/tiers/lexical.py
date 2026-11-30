"""Tier 1: Lexical content-word overlap tier.

Computes stemmed content-word coverage of the claim against each evidence unit.
Can only emit SUPPORTED (when coverage >= t_lex_high) or ABSTAIN. Never emits
UNSUPPORTED or CONTRADICTED because paraphrases have low lexical overlap.
"""

from __future__ import annotations

from groundcheck.schemas import Claim, EvidenceUnit, TierOutcome, Verdict
from groundcheck.text.normalize import content_stems
from groundcheck.tiers.base import EvidenceIndex, Tier, TierContext


class LexicalTier(Tier):
    """Cheap Tier 1 checking stemmed content-word coverage against evidence units."""

    name = "lexical"

    def decide(
        self,
        claim: Claim,
        evidence_index: EvidenceIndex,
        context: TierContext,
    ) -> TierOutcome:
        cfg = context.config
        claim_stems = set(content_stems(claim.text, stemmer_name=cfg.text.stemmer))

        if not evidence_index.units or len(claim_stems) < cfg.tiers.lexical.min_content_words:
            return TierOutcome.abstain(
                tier_name=self.name,
                scores={"lexical_coverage": 0.0},
                reason=(
                    f"Insufficient content words ({len(claim_stems)} < "
                    f"{cfg.tiers.lexical.min_content_words}) or empty evidence."
                ),
            )

        best_unit: EvidenceUnit | None = None
        best_coverage = -1.0
        for unit in evidence_index.units:
            unit_stems = set(content_stems(unit.text, stemmer_name=cfg.text.stemmer))
            coverage = len(claim_stems & unit_stems) / len(claim_stems)
            if coverage > best_coverage:
                best_coverage = coverage
                best_unit = unit

        assert best_unit is not None
        scores = {"lexical_coverage": round(best_coverage, 4)}

        if best_coverage >= cfg.tiers.lexical.t_lex_high:
            return TierOutcome.decided(
                tier_name=self.name,
                verdict=Verdict.SUPPORTED,
                evidence_ids=[best_unit.unit_id],
                score=best_coverage,
                scores=scores,
                reason=(
                    f"Lexical coverage {best_coverage:.3f} >= t_lex_high "
                    f"({cfg.tiers.lexical.t_lex_high:.2f})."
                ),
            )

        return TierOutcome.abstain(
            tier_name=self.name,
            scores=scores,
            evidence_ids=[best_unit.unit_id],
            reason=(
                f"Lexical coverage {best_coverage:.3f} < t_lex_high "
                f"({cfg.tiers.lexical.t_lex_high:.2f}); escalating."
            ),
        )
