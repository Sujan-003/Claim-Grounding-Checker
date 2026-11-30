"""Configuration loading, Pydantic validation, and deterministic config hashing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


class ProjectConfig(BaseModel):
    name: str = "groundcheck"
    dataset_version: str = "v1"


class LLMConfig(BaseModel):
    provider: Literal["gemini", "fake"] = "gemini"
    judge_model: str = "gemini-3.5-flash-lite"
    generator_model: str = "gemini-3.6-flash"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=1024, gt=0)
    concurrency: int = Field(default=2, ge=1)
    max_retries: int = Field(default=5, ge=0)
    base_backoff_seconds: float = Field(default=1.0, gt=0.0)
    max_backoff_seconds: float = Field(default=60.0, gt=0.0)
    cache_dir: str = ".cache/llm"


class EmbeddingsConfig(BaseModel):
    model_name: str = "all-MiniLM-L6-v2"
    cache_dir: str = ".cache/embeddings"
    batch_size: int = Field(default=32, ge=1)


class TextConfig(BaseModel):
    sentence_splitter: Literal["pysbd", "regex"] = "pysbd"
    stemmer: Literal["snowball", "porter"] = "snowball"
    use_llm_claim_decomposer: bool = False


class EvidenceConfig(BaseModel):
    window_size: int = Field(default=2, ge=1)
    top_k: int = Field(default=5, ge=1)


class LexicalTierConfig(BaseModel):
    t_lex_high: float = Field(default=0.75, ge=0.0, le=1.0)
    min_content_words: int = Field(default=2, ge=1)


class EmbeddingTierConfig(BaseModel):
    t_emb_high: float = Field(default=0.78, ge=0.0, le=1.0)
    t_emb_low: float = Field(default=0.35, ge=0.0, le=1.0)


class LLMJudgeTierConfig(BaseModel):
    max_quote_retries: int = Field(default=1, ge=0)
    max_json_retries: int = Field(default=1, ge=0)


class TiersConfig(BaseModel):
    enabled: list[str] = Field(default_factory=lambda: ["lexical", "embedding", "llm_judge"])
    lexical: LexicalTierConfig = Field(default_factory=LexicalTierConfig)
    embedding: EmbeddingTierConfig = Field(default_factory=EmbeddingTierConfig)
    llm_judge: LLMJudgeTierConfig = Field(default_factory=LLMJudgeTierConfig)


class GuardsConfig(BaseModel):
    enabled: bool = False
    numbers_units: bool = False
    dates_times: bool = False
    named_entities: bool = False
    negation_parity: bool = False
    quantifiers_modality: bool = False


class GroundCheckConfig(BaseModel):
    """Top-level validated configuration loaded from YAML."""

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    text: TextConfig = Field(default_factory=TextConfig)
    evidence: EvidenceConfig = Field(default_factory=EvidenceConfig)
    tiers: TiersConfig = Field(default_factory=TiersConfig)
    guards: GuardsConfig = Field(default_factory=GuardsConfig)


def load_config(path: str | Path | None = None) -> GroundCheckConfig:
    """Load and validate YAML config; defaults to configs/default.yaml."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return GroundCheckConfig.model_validate(raw)


def config_hash(config: GroundCheckConfig) -> str:
    """Return a short deterministic SHA-256 digest of all config settings."""
    payload = json.dumps(config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
