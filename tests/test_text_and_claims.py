"""Table-driven tests for normalization, segmentation, and rule-based claim splitting."""

from __future__ import annotations

from pathlib import Path

import pytest

from groundcheck.llm.cache import DiskLLMCache
from groundcheck.llm.fake import FakeLLMClient
from groundcheck.text.claims import split_claims, split_claims_rule_based
from groundcheck.text.normalize import content_stems, extract_numbers_and_units
from groundcheck.text.segment import split_sentences

CLAIM_SPLIT_CASES = [
    pytest.param(
        "The server runs Python 3.12.",
        ["The server runs Python 3.12."],
        id="single_sentence",
    ),
    pytest.param(
        "Refunds take 5 business days. Gift cards are non-refundable.",
        ["Refunds take 5 business days.", "Gift cards are non-refundable."],
        id="two_sentences",
    ),
    pytest.param(
        "Refunds cover laptops, tablets, and phones.",
        ["Refunds cover laptops, tablets, and phones."],
        id="noun_phrase_list_not_split",
    ),
    pytest.param(
        "The policy covers hardware and software.",
        ["The policy covers hardware and software."],
        id="two_item_np_not_split",
    ),
    pytest.param(
        "Alice and Bob maintain the service.",
        ["Alice and Bob maintain the service."],
        id="compound_subject_not_split",
    ),
    pytest.param(
        "The plan costs $20 per month, and users receive priority support.",
        ["The plan costs $20 per month.", "users receive priority support."],
        id="clausal_and_split",
    ),
    pytest.param(
        "The service costs $10, and it includes daily backups.",
        ["The service costs $10.", "The service includes daily backups."],
        id="trivial_pronoun_resolved",
    ),
    pytest.param(
        "Standard shipping is free; express shipping costs $15.",
        ["Standard shipping is free.", "express shipping costs $15."],
        id="semicolon_clausal_split",
    ),
    pytest.param(
        "The kit contains bolts, nuts, and washers; no tools.",
        ["The kit contains bolts, nuts, and washers; no tools."],
        id="semicolon_fragment_not_split",
    ),
    pytest.param(
        "API keys expire after 90 days, but admins can rotate them earlier.",
        ["API keys expire after 90 days.", "admins can rotate them earlier."],
        id="clausal_but_split",
    ),
]


@pytest.mark.parametrize(("answer", "expected"), CLAIM_SPLIT_CASES)
def test_claim_splitter_table(answer: str, expected: list[str]) -> None:
    claims = split_claims_rule_based(answer)
    assert [c.text for c in claims] == expected
    assert all(c.decomposed_by == "rule" for c in claims)


def test_llm_decomposer_counts_calls(tmp_path: Path) -> None:
    client = FakeLLMClient(cache=DiskLLMCache(tmp_path / "llm_cache"))
    claims = split_claims(
        "Shipping takes 3 days. Returns take 7 days.",
        use_llm=True,
        llm_client=client,
        llm_model="gemini-3.8-flash",
    )
    assert len(claims) == 2
    assert all(c.decomposed_by == "llm" for c in claims)
    assert client.cost_tracker.summary().llm_calls == 1


def test_sentence_segmentation_handles_abbreviations() -> None:
    text = "Dr. Rao paid Rs. 1,500 on Monday. The receipt arrived e.g. via email."
    sents_pysbd = split_sentences(text, method="pysbd")
    sents_regex = split_sentences(text, method="regex")
    assert len(sents_pysbd) == 2
    assert len(sents_regex) == 2


def test_number_and_unit_extraction() -> None:
    mentions = extract_numbers_and_units("Delivery takes 5-7 days and costs ₹1,200 with a 15% discount.")
    pairs = {(m.normalized_value, m.unit) for m in mentions}
    assert ("5-7", "day") in pairs
    assert ("1200", "inr") in pairs
    assert ("15", "percent") in pairs


def test_content_stems_removes_stopwords_and_stems() -> None:
    stems = content_stems("Customers are requesting refunds quickly.")
    assert "custom" in stems
    assert "request" in stems
    assert "refund" in stems
    assert "are" not in stems
