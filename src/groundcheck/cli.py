"""Thin CLI entrypoint for GroundCheck."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from groundcheck.config import GroundCheckConfig, config_hash, load_config
from groundcheck.evidence import build_evidence_units
from groundcheck.llm.base import LLMClient
from groundcheck.llm.cache import DiskLLMCache
from groundcheck.llm.fake import FakeLLMClient
from groundcheck.llm.gemini import GeminiClient
from groundcheck.text.claims import split_claims


def build_llm_client(config: GroundCheckConfig, *, offline: bool = False) -> tuple[LLMClient, str]:
    """Create either GeminiClient or FakeLLMClient based on config, flag, and key presence."""
    load_dotenv(override=False)
    cache = DiskLLMCache(config.llm.cache_dir)
    has_key = bool(os.environ.get("GEMINI_API_KEY", "").strip())

    if offline or config.llm.provider == "fake" or not has_key:
        client = FakeLLMClient(cache=cache)
        return client, "OFFLINE / FAKE LLM"

    client = GeminiClient(
        concurrency=config.llm.concurrency,
        max_retries=config.llm.max_retries,
        base_backoff_seconds=config.llm.base_backoff_seconds,
        max_backoff_seconds=config.llm.max_backoff_seconds,
        cache=cache,
    )
    return client, f"LIVE / {config.llm.judge_model}"


def run_demo_skeleton(config_path: str | None = None, *, offline: bool = False) -> dict:
    """Phase 1 smoke demo: split claims, build evidence units, and show active LLM mode."""
    cfg = load_config(config_path)
    llm_client, mode_label = build_llm_client(cfg, offline=offline)

    sources = {
        "policy": (
            "Customers may request a full refund within 30 days of purchase. "
            "Digital gift cards are non-refundable."
        )
    }
    answer = (
        "Customers can request a full refund within 30 days of purchase, "
        "and digital gift cards are refundable."
    )

    claims = split_claims(
        answer,
        sentence_splitter=cfg.text.sentence_splitter,
        use_llm=cfg.text.use_llm_claim_decomposer,
        llm_client=llm_client,
        llm_model=cfg.llm.judge_model,
    )
    units = build_evidence_units(
        sources,
        window_size=cfg.evidence.window_size,
        sentence_splitter=cfg.text.sentence_splitter,
    )
    return {
        "mode": mode_label,
        "config_hash": config_hash(cfg),
        "claims": [c.model_dump() for c in claims],
        "evidence_units": [u.model_dump(exclude={"embedding"}) for u in units],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="groundcheck", description="Cost-aware RAG claim grounding checker.")
    parser.add_argument("--config", default=None, help="Path to YAML config file.")
    parser.add_argument("--offline", action="store_true", help="Force OFFLINE / FAKE LLM mode.")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run built-in demo check.")

    args = parser.parse_args(argv)
    if args.command == "demo":
        payload = run_demo_skeleton(args.config, offline=args.offline)
        print(json.dumps(payload, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
