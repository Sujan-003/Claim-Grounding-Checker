"""Cascade pipeline orchestrator over pluggable Tier implementations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Callable

from groundcheck.config import GroundCheckConfig, config_hash
from groundcheck.embeddings import Embedder
from groundcheck.evidence import build_evidence_units
from groundcheck.llm.base import LLMClient
from groundcheck.schemas import (
    Claim,
    ClaimResult,
    RunReport,
    TierDecisionType,
    TierOutcome,
    TierTraceEntry,
    Verdict,
)
from groundcheck.text.claims import split_claims
from groundcheck.tiers.base import EvidenceIndex, Tier, TierContext
from groundcheck.tiers.embedding import EmbeddingTier
from groundcheck.tiers.lexical import LexicalTier
from groundcheck.tiers.llm_judge import LLMJudgeTier

TierFactory = Callable[[LLMClient], Tier]

TIER_REGISTRY: dict[str, TierFactory] = {
    "lexical": lambda _llm: LexicalTier(),
    "embedding": lambda _llm: EmbeddingTier(),
    "llm_judge": lambda llm: LLMJudgeTier(llm),
}


def build_configured_tiers(config: GroundCheckConfig, llm_client: LLMClient) -> list[Tier]:
    """Instantiate configured tiers in order without hardcoding cascade branches."""
    tiers: list[Tier] = []
    for name in config.tiers.enabled:
        factory = TIER_REGISTRY.get(name)
        if factory is None:
            raise ValueError(f"Unknown tier '{name}' in config.tiers.enabled; known: {sorted(TIER_REGISTRY)}")
        tiers.append(factory(llm_client))
    return tiers


class CascadePipeline:
    """Runs configured tiers in sequence and stops at the first DECIDED outcome."""

    def __init__(
        self,
        *,
        config: GroundCheckConfig,
        embedder: Embedder,
        llm_client: LLMClient,
        mode_label: str,
        tiers: Sequence[Tier] | None = None,
    ) -> None:
        self.config = config
        self.embedder = embedder
        self.llm_client = llm_client
        self.mode_label = mode_label
        self.tiers = list(tiers) if tiers is not None else build_configured_tiers(config, llm_client)

    def check_claim(
        self,
        claim: Claim,
        evidence_index: EvidenceIndex,
    ) -> ClaimResult:
        """Run the tier cascade on one atomic claim and return a full ClaimResult trace."""
        context = TierContext(config=self.config)
        trace: list[TierTraceEntry] = []
        decided_outcome: TierOutcome | None = None
        llm_called = False

        for tier in self.tiers:
            outcome = tier.decide(claim, evidence_index, context)
            if tier.name == "llm_judge":
                llm_called = True
            trace.append(
                TierTraceEntry(
                    tier_name=outcome.tier_name,
                    status=outcome.status,
                    verdict=outcome.verdict,
                    score=outcome.score,
                    scores=outcome.scores,
                    evidence_ids=outcome.evidence_ids,
                    reason=outcome.reason,
                    quote=outcome.quote,
                    quote_verified=outcome.quote_verified,
                    guard_report=outcome.guard_report,
                )
            )
            if outcome.status == TierDecisionType.DECIDED:
                decided_outcome = outcome
                break

        if decided_outcome is None:
            # Occurs only in single-tier baselines (e.g. B0 lexical-only) when all enabled tiers abstain.
            final_verdict = Verdict.UNSUPPORTED
            decided_by = "abstain_fallback"
            evidence_ids: list[str] = []
            reason = "All configured tiers abstained without an escalation tier."
            quote = None
            quote_verified = None
            guard_report = None
        else:
            assert decided_outcome.verdict is not None
            final_verdict = decided_outcome.verdict
            decided_by = decided_outcome.tier_name
            evidence_ids = decided_outcome.evidence_ids
            reason = decided_outcome.reason
            quote = decided_outcome.quote
            quote_verified = decided_outcome.quote_verified
            guard_report = decided_outcome.guard_report

        evidence_texts = [
            evidence_index.unit_by_id[eid].text
            for eid in evidence_ids
            if eid in evidence_index.unit_by_id
        ]

        return ClaimResult(
            claim=claim,
            verdict=final_verdict,
            decided_by=decided_by,
            llm_called=llm_called,
            evidence_ids=evidence_ids,
            evidence_texts=evidence_texts,
            quote=quote,
            quote_verified=quote_verified,
            reason=reason,
            guard_report=guard_report,
            trace=trace,
        )

    def check(
        self,
        sources: Mapping[str, str] | Sequence[tuple[str, str]] | Sequence[str],
        answer: str,
    ) -> RunReport:
        """Split an answer into atomic claims and check each claim through the cascade."""
        self.llm_client.cost_tracker.reset()
        claims = split_claims(
            answer,
            sentence_splitter=self.config.text.sentence_splitter,
            use_llm=self.config.text.use_llm_claim_decomposer,
            llm_client=self.llm_client,
            llm_model=self.config.llm.judge_model,
        )
        units = build_evidence_units(
            sources,
            window_size=self.config.evidence.window_size,
            sentence_splitter=self.config.text.sentence_splitter,
        )
        evidence_index = EvidenceIndex(units, self.embedder)

        results = [self.check_claim(claim, evidence_index) for claim in claims]
        return RunReport(
            results=results,
            cost=self.llm_client.cost_tracker.summary(),
            mode_label=self.mode_label,
            config_hash=config_hash(self.config),
            tiers_executed=[t.name for t in self.tiers],
        )
