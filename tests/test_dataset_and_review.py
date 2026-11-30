"""Tests for Phase 4 source corpus constraints, perturbations, split isolation, and CSV review."""

from __future__ import annotations

import json
from pathlib import Path

from eval.build_dataset import (
    DEV_PATH,
    MANIFEST_PATH,
    SOURCES_DIR,
    TEST_PATH,
    _rule_changed_number,
    _rule_flipped_negation,
)
from eval.review_labels import (
    CSV_COLUMNS,
    export_csv,
    import_csv_text,
    load_dataset_rows,
    review_summary,
)


def test_source_corpus_requirements() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert 15 <= len(manifest) <= 20
    public_count = sum(1 for m in manifest if m["is_real_public_text"])
    long_count = sum(1 for m in manifest if m["word_count"] > 400)
    assert public_count >= 5
    assert long_count >= 3

    dev_sources = {m["source_id"] for m in manifest if m["split"] == "dev"}
    test_sources = {m["source_id"] for m in manifest if m["split"] == "test"}
    assert dev_sources and test_sources
    assert dev_sources.isdisjoint(test_sources)

    for m in manifest:
        assert (SOURCES_DIR / m["file"]).exists()


def test_rule_based_perturbations() -> None:
    num_item = _rule_changed_number(["Customers may request a refund within 30 days of purchase."])
    assert num_item is not None
    assert num_item.label == "CONTRADICTED"
    assert num_item.perturbation_type == "changed_number"
    assert "30" not in num_item.claim

    neg_item = _rule_flipped_negation(["Digital gift cards are non-refundable."])
    assert neg_item is not None
    assert neg_item.label == "CONTRADICTED"
    assert neg_item.perturbation_type == "near_opposite_lexical"
    assert "refundable" in neg_item.claim.lower()
    assert "non-refundable" not in neg_item.claim.lower()


def test_generated_dataset_splits_and_schema_if_present() -> None:
    if not DEV_PATH.exists() or not TEST_PATH.exists():
        return
    dev_rows = load_dataset_rows("dev")
    test_rows = load_dataset_rows("test")
    assert 150 <= len(dev_rows) + len(test_rows) <= 250
    assert {r["source_id"] for r in dev_rows}.isdisjoint({r["source_id"] for r in test_rows})
    for row in dev_rows + test_rows:
        assert row["label"] in {"SUPPORTED", "UNSUPPORTED", "CONTRADICTED"}
        assert row["perturbation_type"]
        assert "generator_model" in row


def test_csv_review_round_trip(tmp_path: Path, monkeypatch) -> None:
    import eval.review_labels as rl

    dev_file = tmp_path / "dataset_dev.jsonl"
    test_file = tmp_path / "dataset_test.jsonl"
    sample_dev = {
        "claim_id": "s1::c00",
        "split": "dev",
        "source_id": "s1",
        "answer_id": "s1::a0",
        "claim": "Sample claim.",
        "label": "SUPPORTED",
        "machine_label": "SUPPORTED",
        "perturbation_type": "faithful_verbatim",
        "evidence_hint": "Sample claim.",
        "human_reviewed": False,
        "review_note": "",
    }
    sample_test = {
        "claim_id": "s2::c00",
        "split": "test",
        "source_id": "s2",
        "answer_id": "s2::a0",
        "claim": "Another claim.",
        "label": "UNSUPPORTED",
        "machine_label": "UNSUPPORTED",
        "perturbation_type": "absent_addition",
        "evidence_hint": "",
        "human_reviewed": False,
        "review_note": "",
    }
    dev_file.write_text(json.dumps(sample_dev) + "\n", encoding="utf-8")
    test_file.write_text(json.dumps(sample_test) + "\n", encoding="utf-8")
    monkeypatch.setattr(rl, "DEV_PATH", dev_file)
    monkeypatch.setattr(rl, "TEST_PATH", test_file)

    csv_path = tmp_path / "review.csv"
    assert export_csv(csv_path, split="all") == 2
    csv_lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert csv_lines[0] == ",".join(CSV_COLUMNS)

    # Flip s1::c00 from SUPPORTED -> CONTRADICTED and discard s2::c00 as ambiguous
    updated_csv = csv_lines[0] + "\n"
    updated_csv += csv_lines[1].replace(",SUPPORTED,SUPPORTED,", ",CONTRADICTED,SUPPORTED,") + "\n"
    # s2::c00: mark human_reviewed=True, discarded=True, discard_reason=ambiguous
    updated_csv += csv_lines[2].replace(",False,False,,", ",True,True,ambiguous,") + "\n"

    summary = import_csv_text(updated_csv)
    assert summary["updated_rows"] == 2
    assert summary["reviewed_total"] == 2
    assert summary["flipped_from_machine"] == 1
    assert summary["discarded"] == 1

    reloaded_dev = rl.load_dataset_rows("dev")
    assert reloaded_dev[0]["label"] == "CONTRADICTED"
    assert reloaded_dev[0]["human_reviewed"] is True
    assert reloaded_dev[0]["discarded"] is False

    # Discarded claims are excluded when exclude_discarded=True
    assert len(rl.load_dataset_rows("test", exclude_discarded=False)) == 1
    assert len(rl.load_dataset_rows("test", exclude_discarded=True)) == 0

    rep = review_summary()
    assert rep["dev"] == {"total": 1, "reviewed": 1, "flipped": 1, "discarded": 0, "active": 1}
    assert rep["test"] == {"total": 1, "reviewed": 1, "flipped": 0, "discarded": 1, "active": 0}
    assert rep["total"] == {"total": 2, "reviewed": 2, "flipped": 1, "discarded": 1, "active": 1}
