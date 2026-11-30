"""Resumable evaluation dataset builder combining rule-based perturbations and Gemini generation.

Splits strictly by source_id into dataset_dev.jsonl and dataset_test.jsonl,
verifies zero overlap with judge few-shot scenarios, and records generation cost.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

from groundcheck.config import config_hash, load_config
from groundcheck.llm.cache import DiskLLMCache
from groundcheck.llm.fake import FakeLLMClient
from groundcheck.llm.gemini import GeminiClient
from groundcheck.rubric import LABELING_RUBRIC
from groundcheck.text.segment import split_sentences

DATA_DIR = Path(__file__).resolve().parent / "data"
SOURCES_DIR = DATA_DIR / "sources"
MANIFEST_PATH = SOURCES_DIR / "manifest.json"
RAW_GEN_DIR = DATA_DIR / "raw_generated"
DEV_PATH = DATA_DIR / "dataset_dev.jsonl"
TEST_PATH = DATA_DIR / "dataset_test.jsonl"
BUILD_META_PATH = DATA_DIR / "build_metadata.json"

FORBIDDEN_SCENARIO_MARKERS = (
    "library books",
    "renewed twice online",
    "trains on line b",
    "line b",
    "heavy snow",
    "museum opens at",
    "espresso and cold brew",
    "free wi-fi",
)

PERTURBATION_TYPES = Literal[
    "faithful_verbatim",
    "faithful_paraphrase",
    "cross_sentence_supported",
    "cross_sentence_trap",
    "changed_number",
    "swapped_entity",
    "flipped_negation",
    "near_opposite_lexical",
    "absent_addition",
    "over_generalisation",
]


class GeneratedClaimItem(BaseModel):
    claim: str
    label: Literal["SUPPORTED", "UNSUPPORTED", "CONTRADICTED"]
    perturbation_type: PERTURBATION_TYPES
    evidence_hint: str


class GeneratedClaimBundle(BaseModel):
    claims: list[GeneratedClaimItem]


def _rule_changed_number(sentences: list[str]) -> GeneratedClaimItem | None:
    """Deterministically mutate one numeric value in a sentence to create CONTRADICTED."""
    num_re = re.compile(r"\b(\d+(?:\.\d+)?)\b")
    for sent in sentences:
        if len(sent.split()) < 6:
            continue
        for m in num_re.finditer(sent):
            raw = m.group(1)
            # Avoid mutating 4-digit years when simpler quantities exist, or shift clearly.
            val = float(raw)
            if val == 0:
                new_val = "3"
            elif "." in raw:
                new_val = f"{round(val + 1.5, 2)}"
            elif 1900 <= val <= 2100:
                new_val = str(int(val) + 4)
            else:
                iv = int(val)
                new_val = str(max(1, iv // 2) if iv >= 4 else iv + 3)
            if new_val == raw:
                continue
            mutated = sent[: m.start()] + new_val + sent[m.end() :]
            return GeneratedClaimItem(
                claim=mutated,
                label="CONTRADICTED",
                perturbation_type="changed_number",
                evidence_hint=sent,
            )
    return None


def _rule_flipped_negation(sentences: list[str]) -> GeneratedClaimItem | None:
    """Deterministically flip polarity or near-opposite prefix in a sentence."""
    near_opposites = [
        (r"\bnon-refundable\b", "refundable", "near_opposite_lexical"),
        (r"\bnon-transferable\b", "transferable", "near_opposite_lexical"),
        (r"\bineligible\b", "eligible", "near_opposite_lexical"),
        (r"\birreversible\b", "reversible", "near_opposite_lexical"),
        (r"\bexcluded\b", "included", "near_opposite_lexical"),
        (r"\bprohibited\b", "permitted", "near_opposite_lexical"),
    ]
    for sent in sentences:
        for pat, repl, ptype in near_opposites:
            if re.search(pat, sent, re.IGNORECASE):
                mutated = re.sub(pat, repl, sent, count=1, flags=re.IGNORECASE)
                return GeneratedClaimItem(
                    claim=mutated,
                    label="CONTRADICTED",
                    perturbation_type=ptype,  # type: ignore[arg-type]
                    evidence_hint=sent,
                )

    polarity_flips = [
        (r"\bcannot\b", "can"),
        (r"\bcan\s+not\b", "can"),
        (r"\bnever\b", "always"),
        (r"\bare\s+not\b", "are"),
        (r"\bis\s+not\b", "is"),
        (r"\bdo\s+not\b", "always"),
        (r"\bdoes\s+not\b", "always"),
    ]
    for sent in sentences:
        for pat, repl in polarity_flips:
            if re.search(pat, sent, re.IGNORECASE):
                mutated = re.sub(pat, repl, sent, count=1, flags=re.IGNORECASE)
                return GeneratedClaimItem(
                    claim=mutated,
                    label="CONTRADICTED",
                    perturbation_type="flipped_negation",
                    evidence_hint=sent,
                )
    return None


def _build_generation_prompt(source_id: str, passage: str) -> str:
    return (
        "You are generating an evaluation dataset for a RAG claim-grounding checker.\n"
        "Given ONLY the source passage below, write exactly 9 self-contained atomic claims "
        "covering ALL of the following types:\n"
        "1. `faithful_verbatim` (1 claim): closely matches one sentence -> SUPPORTED.\n"
        "2. `faithful_paraphrase` (2 claims): rephrased with synonyms/voice, or omitting a minor qualifier -> SUPPORTED.\n"
        "3. `cross_sentence_supported` (1 claim): combines facts from two adjacent sentences accurately -> SUPPORTED.\n"
        "4. `cross_sentence_trap` (1 claim): recombines words/entities from two neighboring sentences so it looks lexically similar, but states a false relationship -> CONTRADICTED.\n"
        "5. `swapped_entity` (1 claim): swaps a named entity, role, city, or component for a wrong one -> CONTRADICTED.\n"
        "6. `near_opposite_lexical` (1 claim): uses near-opposite phrasing (e.g. eligible vs ineligible, included vs excluded, refundable vs non-refundable, reversible vs irreversible) or polarity flip -> CONTRADICTED.\n"
        "7. `absent_addition` (1 claim): adds a plausible-sounding extra fact, benefit, or reason not stated in the passage -> UNSUPPORTED.\n"
        "8. `over_generalisation` (1 claim): strengthens a hedged source statement (e.g. 'may'->'must', 'sometimes'->'always', 'most'->'all') -> UNSUPPORTED.\n\n"
        f"{LABELING_RUBRIC}\n\n"
        "CONSTRAINTS:\n"
        "- Every claim must be one clear standalone sentence.\n"
        "- `evidence_hint` must copy the relevant source sentence(s) (or empty string if absent_addition).\n"
        "- Stay strictly within this passage's domain; never mention libraries, trains, museums, or cafes.\n\n"
        f"Source ID: {source_id}\n"
        f"<source_passage>\n{passage.strip()}\n</source_passage>\n\n"
        "Return strict JSON matching schema: {claims: [{claim, label, perturbation_type, evidence_hint}]}."
    )


def _contains_forbidden_marker(text: str) -> str | None:
    lowered = text.lower()
    for marker in FORBIDDEN_SCENARIO_MARKERS:
        if marker in lowered:
            return marker
    return None


def _build_offline_fallback(source_id: str, sentences: list[str]) -> list[GeneratedClaimItem]:
    s0 = sentences[0] if sentences else "The document provides policy details."
    s1 = sentences[1] if len(sentences) > 1 else s0
    items = [
        GeneratedClaimItem(claim=s0, label="SUPPORTED", perturbation_type="faithful_verbatim", evidence_hint=s0),
        GeneratedClaimItem(claim=s1, label="SUPPORTED", perturbation_type="faithful_paraphrase", evidence_hint=s1),
        GeneratedClaimItem(
            claim=f"In summary, {s0[0].lower() + s0[1:]}",
            label="SUPPORTED",
            perturbation_type="cross_sentence_supported",
            evidence_hint=f"{s0} {s1}",
        ),
        GeneratedClaimItem(
            claim="Customers always receive an automatic lifetime global warranty on every item.",
            label="UNSUPPORTED",
            perturbation_type="over_generalisation",
            evidence_hint=s0,
        ),
        GeneratedClaimItem(
            claim="The organization maintains an independent 24-hour hotline in Zurich.",
            label="UNSUPPORTED",
            perturbation_type="absent_addition",
            evidence_hint="",
        ),
    ]
    return items


def build_dataset(*, config_path: str | None = None, offline: bool = False, force: bool = False) -> dict:
    load_dotenv(override=False)
    cfg = load_config(config_path)
    RAW_GEN_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    cache = DiskLLMCache(cfg.llm.cache_dir)
    has_key = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    if offline or cfg.llm.provider == "fake" or not has_key:
        llm_client = FakeLLMClient(cache=cache)
        mode_label = "OFFLINE / FAKE LLM"
        model_id = f"fake/{cfg.llm.generator_model}"
    else:
        llm_client = GeminiClient(
            concurrency=cfg.llm.concurrency,
            max_retries=cfg.llm.max_retries,
            base_backoff_seconds=cfg.llm.base_backoff_seconds,
            max_backoff_seconds=cfg.llm.max_backoff_seconds,
            cache=cache,
        )
        mode_label = f"LIVE / {cfg.llm.generator_model}"
        model_id = cfg.llm.generator_model

    rows_by_split: dict[str, list[dict]] = {"dev": [], "test": []}
    skipped_cached_sources = 0

    for s_idx, entry in enumerate(manifest, start=1):
        sid = entry["source_id"]
        split = entry["split"]
        passage = (SOURCES_DIR / entry["file"]).read_text(encoding="utf-8").strip()
        sentences = split_sentences(passage, method=cfg.text.sentence_splitter)

        raw_file = RAW_GEN_DIR / f"{sid}.json"
        if raw_file.exists() and not force:
            bundle_items = [GeneratedClaimItem.model_validate(x) for x in json.loads(raw_file.read_text(encoding="utf-8"))]
            skipped_cached_sources += 1
        else:
            print(f"[{s_idx}/{len(manifest)}] generating claims for {sid} ({split})...", file=sys.stderr, flush=True)
            collected: list[GeneratedClaimItem] = []

            # 1) Deterministic rule-based perturbations (changed_number & polarity/near-opposite)
            num_item = _rule_changed_number(sentences)
            if num_item is not None:
                collected.append(num_item)
            neg_item = _rule_flipped_negation(sentences)
            if neg_item is not None:
                collected.append(neg_item)

            # 2) Generator LLM claims (gemini-3.6-flash)
            if mode_label.startswith("OFFLINE"):
                llm_items = _build_offline_fallback(sid, sentences)
            else:
                prompt = _build_generation_prompt(sid, passage)
                parsed = None
                last_err: Exception | None = None
                for attempt in range(3):
                    resp = llm_client.generate_json(
                        model=cfg.llm.generator_model,
                        prompt=prompt,
                        response_schema=GeneratedClaimBundle,
                        temperature=cfg.llm.temperature,
                        max_output_tokens=8192,
                        cache_salt="" if attempt == 0 else f"gen_repair_{attempt}",
                    )
                    try:
                        parsed = GeneratedClaimBundle.model_validate(json.loads(resp.text))
                        break
                    except (json.JSONDecodeError, ValidationError) as exc:
                        last_err = exc
                        print(
                            f"  retrying {sid} JSON parse ({exc}); attempt {attempt + 1}/3",
                            file=sys.stderr,
                            flush=True,
                        )
                if parsed is None:
                    raise RuntimeError(f"Failed to parse generated claims for {sid}") from last_err
                llm_items = parsed.claims

            for item in llm_items:
                marker = _contains_forbidden_marker(item.claim)
                if marker is not None:
                    raise ValueError(f"Generated claim for {sid} violated isolation marker '{marker}': {item.claim}")
                collected.append(item)

            # Deduplicate claims by normalized text while preserving order
            seen: set[str] = set()
            deduped: list[GeneratedClaimItem] = []
            for item in collected:
                key = item.claim.strip().lower()
                if key not in seen:
                    seen.add(key)
                    deduped.append(item)
            bundle_items = deduped

            tmp = raw_file.with_suffix(".tmp.json")
            tmp.write_text(
                json.dumps([x.model_dump() for x in bundle_items], indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp, raw_file)

        for idx, item in enumerate(bundle_items):
            claim_id = f"{sid}::c{idx:02d}"
            # Group claims into mixed answers of ~4 claims each
            answer_id = f"{sid}::a{idx // 4}"
            rows_by_split[split].append(
                {
                    "claim_id": claim_id,
                    "source_id": sid,
                    "split": split,
                    "answer_id": answer_id,
                    "claim": item.claim.strip(),
                    "label": item.label,
                    "machine_label": item.label,
                    "perturbation_type": item.perturbation_type,
                    "evidence_hint": item.evidence_hint.strip(),
                    "human_reviewed": False,
                    "discarded": False,
                    "discard_reason": "",
                    "review_note": "",
                    "dataset_version": cfg.project.dataset_version,
                    "generator_model": model_id,
                }
            )

    for split, path in (("dev", DEV_PATH), ("test", TEST_PATH)):
        tmp = path.with_suffix(".tmp.jsonl")
        tmp.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows_by_split[split]) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, path)

    cost = llm_client.cost_tracker.summary().model_dump()
    counts = {}
    for split in ("dev", "test"):
        by_label: dict[str, int] = {}
        by_type: dict[str, int] = {}
        for row in rows_by_split[split]:
            by_label[row["label"]] = by_label.get(row["label"], 0) + 1
            by_type[row["perturbation_type"]] = by_type.get(row["perturbation_type"], 0) + 1
        counts[split] = {"total": len(rows_by_split[split]), "by_label": by_label, "by_perturbation": by_type}

    metadata = {
        "mode": mode_label,
        "dataset_version": cfg.project.dataset_version,
        "generator_model": model_id,
        "judge_model_configured": cfg.llm.judge_model,
        "config_hash": config_hash(cfg),
        "run_date_utc": datetime.now(timezone.utc).isoformat(),
        "package_versions": {
            "groundcheck": importlib.metadata.version("groundcheck"),
            "google-genai": importlib.metadata.version("google-genai"),
            "pydantic": importlib.metadata.version("pydantic"),
        },
        "skipped_cached_sources": skipped_cached_sources,
        "generation_cost": cost,
        "total_retries": getattr(llm_client, "total_retries", 0),
        "rate_limit_retries": getattr(llm_client, "rate_limit_retries", 0),
        "counts": counts,
    }
    BUILD_META_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build dev/test grounding evaluation dataset.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--force", action="store_true", help="Regenerate even if raw_generated/<source_id>.json exists.")
    args = parser.parse_args(argv)
    meta = build_dataset(config_path=args.config, offline=args.offline, force=args.force)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
