"""Core data schemas for GroundCheck.

All public outputs, tier decisions, and cost metrics pass through these Pydantic
models so CLI, evaluation scripts, and UI consume one consistent contract.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class Verdict(str, Enum):
    """Ground-truth and predicted grounding labels for an atomic claim."""

    SUPPORTED = "SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    CONTRADICTED = "CONTRADICTED"


class Claim(BaseModel):
    """An atomic statement extracted from an LLM-generated answer."""

    claim_id: str
    text: str
    source_sentence: str
    claim_index: int
    decomposed_by: Literal["rule", "llm"] = "rule"


class EvidenceUnit(BaseModel):
    """A single sentence or sliding window extracted from a source passage."""

    unit_id: str
    source_id: str
    sentence_indices: list[int]
    text: str
    embedding: Optional[list[float]] = None


class GuardCheck(BaseModel):
    """Result from a single guard check comparing claim vs candidate evidence."""

    guard_name: str
    passed: bool
    reason: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class GuardReport(BaseModel):
    """Aggregated guard outcomes for a candidate cheap-tier SUPPORTED decision."""

    passed: bool = True
    failed_guards: list[str] = Field(default_factory=list)
    checks: list[GuardCheck] = Field(default_factory=list)


class TierDecisionType(str, Enum):
    """Whether a cascade tier resolved the claim or escalated it."""

    DECIDED = "DECIDED"
    ABSTAIN = "ABSTAIN"


class TierOutcome(BaseModel):
    """Unified return type for every cascade tier."""

    status: TierDecisionType
    tier_name: str
    verdict: Optional[Verdict] = None
    evidence_ids: list[str] = Field(default_factory=list)
    score: Optional[float] = None
    scores: dict[str, float] = Field(default_factory=dict)
    reason: str = ""
    quote: Optional[str] = None
    quote_verified: Optional[bool] = None
    guard_report: Optional[GuardReport] = None

    @classmethod
    def decided(
        cls,
        *,
        tier_name: str,
        verdict: Verdict,
        evidence_ids: list[str],
        score: Optional[float] = None,
        scores: Optional[dict[str, float]] = None,
        reason: str = "",
        quote: Optional[str] = None,
        quote_verified: Optional[bool] = None,
        guard_report: Optional[GuardReport] = None,
    ) -> "TierOutcome":
        """Construct a terminal DECIDED outcome for the cascade."""
        return cls(
            status=TierDecisionType.DECIDED,
            tier_name=tier_name,
            verdict=verdict,
            evidence_ids=evidence_ids,
            score=score,
            scores=scores or {},
            reason=reason,
            quote=quote,
            quote_verified=quote_verified,
            guard_report=guard_report,
        )

    @classmethod
    def abstain(
        cls,
        *,
        tier_name: str,
        scores: Optional[dict[str, float]] = None,
        reason: str = "",
        evidence_ids: Optional[list[str]] = None,
        guard_report: Optional[GuardReport] = None,
    ) -> "TierOutcome":
        """Construct an ABSTAIN outcome that passes the claim to the next tier."""
        return cls(
            status=TierDecisionType.ABSTAIN,
            tier_name=tier_name,
            scores=scores or {},
            reason=reason,
            evidence_ids=evidence_ids or [],
            guard_report=guard_report,
        )


class TierTraceEntry(BaseModel):
    """Audit record of one tier's evaluation during pipeline execution."""

    tier_name: str
    status: TierDecisionType
    verdict: Optional[Verdict] = None
    score: Optional[float] = None
    scores: dict[str, float] = Field(default_factory=dict)
    evidence_ids: list[str] = Field(default_factory=list)
    reason: str = ""
    quote: Optional[str] = None
    quote_verified: Optional[bool] = None
    guard_report: Optional[GuardReport] = None


class ClaimResult(BaseModel):
    """Final verdict and full explanation trace for a single claim."""

    claim: Claim
    verdict: Verdict
    decided_by: str
    llm_called: bool
    evidence_ids: list[str] = Field(default_factory=list)
    evidence_texts: list[str] = Field(default_factory=list)
    quote: Optional[str] = None
    quote_verified: Optional[bool] = None
    reason: str = ""
    guard_report: Optional[GuardReport] = None
    trace: list[TierTraceEntry] = Field(default_factory=list)


class CostSummary(BaseModel):
    """Accounted LLM usage across a run (distinguishing real API calls vs cache hits)."""

    llm_calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    token_source: Literal["api_usage_metadata", "estimated_chars_div_4", "mixed", "none"] = "none"
    total_latency_ms: float = 0.0


class RunReport(BaseModel):
    """Complete output of checking one RAG answer against source passages."""

    results: list[ClaimResult]
    cost: CostSummary
    mode_label: str
    config_hash: str
    tiers_executed: list[str]
