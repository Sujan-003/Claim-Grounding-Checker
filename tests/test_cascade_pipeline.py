"""Tests for Phase 3 cascade v0 tiers, routing invariants, and tier pluggability."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from groundcheck.config import load_config
from groundcheck.evidence import build_evidence_units
from groundcheck.llm.cache import DiskLLMCache
from groundcheck.llm.fake import FakeLLMClient
from groundcheck.pipeline import CascadePipeline
from groundcheck.schemas import Claim, TierDecisionType, TierOutcome, Verdict
from groundcheck.tiers.base import EvidenceIndex, Tier, TierContext
from groundcheck.tiers.embedding import EmbeddingTier
from groundcheck.tiers.lexical import LexicalTier


class DeterministicEmbedder:
    """Fast deterministic embedder with controllable vector overlap for invariant tests."""

    model_name = "deterministic-test-embedder"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vecs = []
        for text in texts:
            v = np.zeros(64, dtype=np.float32)
            for tok in text.lower().split():
                idx = sum(ord(c) for c in tok) % 64
                v[idx] += 1.0
            norm = np.linalg.norm(v)
            if norm > 0:
                v /= norm
            vecs.append(v)
        return np.vstack(vecs)


class SpyLLMJudgeTier(Tier):
    """Counts invocations to prove earlier DECIDED tiers never escalate to the LLM."""

    name = "llm_judge"

    def __init__(self) -> None:
        self.calls = 0

    def decide(self, claim: Claim, evidence_index: EvidenceIndex, context: TierContext) -> TierOutcome:
        self.calls += 1
        return TierOutcome.decided(
            tier_name=self.name,
            verdict=Verdict.UNSUPPORTED,
            evidence_ids=[],
            reason="spy judge fallback",
        )


def test_lexical_never_emits_unsupported_or_contradicted() -> None:
    cfg = load_config()
    units = build_evidence_units({"s": "Standard shipping arrives in five business days."})
    index = EvidenceIndex(units, DeterministicEmbedder())
    tier = LexicalTier()

    unrelated = Claim(
        claim_id="c0",
        text="Quantum computers operate near absolute zero.",
        source_sentence="Quantum computers operate near absolute zero.",
        claim_index=0,
    )
    out = tier.decide(unrelated, index, TierContext(config=cfg))
    assert out.status == TierDecisionType.ABSTAIN
    assert out.verdict is None


def test_embedding_never_emits_contradicted() -> None:
    cfg = load_config()
    units = build_evidence_units({"s": "Digital gift cards are non-refundable."})
    index = EvidenceIndex(units, DeterministicEmbedder())
    tier = EmbeddingTier()

    for text in (
        "Digital gift cards are refundable.",
        "Digital gift cards are not non-refundable.",
        "Unrelated topic about marine biology.",
    ):
        claim = Claim(claim_id="c0", text=text, source_sentence=text, claim_index=0)
        out = tier.decide(claim, index, TierContext(config=cfg))
        assert out.verdict != Verdict.CONTRADICTED


def test_routing_invariant_lexical_decided_never_calls_llm(tmp_path: Path) -> None:
    cfg = load_config()
    llm = FakeLLMClient(cache=DiskLLMCache(tmp_path / "llm"))
    spy = SpyLLMJudgeTier()
    pipeline = CascadePipeline(
        config=cfg,
        embedder=DeterministicEmbedder(),
        llm_client=llm,
        mode_label="OFFLINE / TEST",
        tiers=[LexicalTier(), EmbeddingTier(), spy],
    )

    report = pipeline.check(
        {"policy": "Customers may request a full refund within 30 days of purchase."},
        "Customers may request a full refund within 30 days of purchase.",
    )
    assert len(report.results) == 1
    res = report.results[0]
    assert res.verdict == Verdict.SUPPORTED
    assert res.decided_by == "lexical"
    assert res.llm_called is False
    assert [t.tier_name for t in res.trace] == ["lexical"]
    assert spy.calls == 0


def test_routing_invariant_embedding_decided_never_calls_llm(tmp_path: Path) -> None:
    cfg = load_config()
    llm = FakeLLMClient(cache=DiskLLMCache(tmp_path / "llm"))
    spy = SpyLLMJudgeTier()
    pipeline = CascadePipeline(
        config=cfg,
        embedder=DeterministicEmbedder(),
        llm_client=llm,
        mode_label="OFFLINE / TEST",
        tiers=[LexicalTier(), EmbeddingTier(), spy],
    )

    report = pipeline.check(
        {"policy": "Customers may request a full refund within 30 days of purchase."},
        "Zebras migrate across African savannas every autumn.",
    )
    assert len(report.results) == 1
    res = report.results[0]
    assert res.verdict == Verdict.UNSUPPORTED
    assert res.decided_by == "embedding"
    assert res.llm_called is False
    assert [t.tier_name for t in res.trace] == ["lexical", "embedding"]
    assert spy.calls == 0


def test_pluggable_custom_tier_without_modifying_pipeline(tmp_path: Path) -> None:
    class AlwaysContradictedTier(Tier):
        name = "custom_nli"

        def decide(self, claim: Claim, evidence_index: EvidenceIndex, context: TierContext) -> TierOutcome:
            return TierOutcome.decided(
                tier_name=self.name,
                verdict=Verdict.CONTRADICTED,
                evidence_ids=[evidence_index.units[0].unit_id],
                score=0.99,
                reason="custom tier override",
            )

    cfg = load_config()
    llm = FakeLLMClient(cache=DiskLLMCache(tmp_path / "llm"))
    spy = SpyLLMJudgeTier()
    pipeline = CascadePipeline(
        config=cfg,
        embedder=DeterministicEmbedder(),
        llm_client=llm,
        mode_label="OFFLINE / TEST",
        tiers=[AlwaysContradictedTier(), spy],
    )
    report = pipeline.check({"s": "Water boils at 100 C."}, "Water boils at 50 C.")
    assert report.results[0].decided_by == "custom_nli"
    assert report.results[0].verdict == Verdict.CONTRADICTED
    assert spy.calls == 0
