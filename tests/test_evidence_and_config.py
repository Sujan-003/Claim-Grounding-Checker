"""Tests for config loading, evidence windowing, and CLI offline skeleton."""

from __future__ import annotations

from groundcheck.cli import run_demo_skeleton
from groundcheck.config import config_hash, load_config
from groundcheck.evidence import build_evidence_units


def test_default_config_loads_and_hashes_deterministically() -> None:
    cfg1 = load_config()
    cfg2 = load_config()
    assert cfg1.llm.judge_model == "gemini-3.8-flash"
    assert cfg1.llm.generator_model == "gemini-3.5-flash-lite"
    assert cfg1.guards.enabled is False
    assert config_hash(cfg1) == config_hash(cfg2)


def test_build_evidence_units_windows() -> None:
    sources = {
        "doc1": "First sentence. Second sentence. Third sentence.",
        "doc2": "Only one sentence.",
    }
    units = build_evidence_units(sources, window_size=2)
    doc1_units = [u for u in units if u.source_id == "doc1"]
    doc2_units = [u for u in units if u.source_id == "doc2"]

    # 3 singles + 2 sliding windows of length 2
    assert [u.sentence_indices for u in doc1_units] == [[0], [1], [2], [0, 1], [1, 2]]
    assert [u.sentence_indices for u in doc2_units] == [[0]]
    assert doc1_units[3].text == "First sentence. Second sentence."


def test_cli_demo_skeleton_offline() -> None:
    out = run_demo_skeleton(offline=True)
    assert out["mode"] == "OFFLINE / FAKE LLM"
    assert len(out["claims"]) == 2
    assert len(out["evidence_units"]) == 3
