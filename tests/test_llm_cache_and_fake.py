"""Tests for LLM disk cache hits, cost accounting, and FakeLLM determinism."""

from __future__ import annotations

from pathlib import Path

from groundcheck.llm.cache import DiskLLMCache
from groundcheck.llm.fake import FakeLLMClient


SAMPLE_JUDGE_PROMPT = (
    "Evaluate the claim.\n"
    "<claim>Refunds are available within 30 days.</claim>\n"
    '<evidence_unit id="doc::s0">Customers can request a refund within 30 days of purchase.</evidence_unit>'
)


def test_disk_cache_hit_skips_second_call(tmp_path: Path) -> None:
    cache = DiskLLMCache(tmp_path / "llm")
    client = FakeLLMClient(cache=cache)

    r1 = client.generate_json(model="gemini-3.8-flash", prompt=SAMPLE_JUDGE_PROMPT)
    r2 = client.generate_json(model="gemini-3.8-flash", prompt=SAMPLE_JUDGE_PROMPT)

    assert r1.cached is False
    assert r2.cached is True
    assert r1.text == r2.text

    summary = client.cost_tracker.summary()
    assert summary.llm_calls == 1
    assert summary.cache_hits == 1
    assert summary.token_source == "estimated_chars_div_4"
    assert summary.input_tokens > 0
    assert summary.output_tokens > 0


def test_fake_llm_determinism(tmp_path: Path) -> None:
    c1 = FakeLLMClient(cache=DiskLLMCache(tmp_path / "c1"))
    c2 = FakeLLMClient(cache=DiskLLMCache(tmp_path / "c2"))

    out1 = c1.generate_json(model="gemini-3.8-flash", prompt=SAMPLE_JUDGE_PROMPT)
    out2 = c2.generate_json(model="gemini-3.8-flash", prompt=SAMPLE_JUDGE_PROMPT)

    assert out1.text == out2.text
    assert out1.is_fake is True
    assert out2.is_fake is True
