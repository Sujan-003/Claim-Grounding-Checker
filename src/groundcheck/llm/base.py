"""LLM client abstraction shared across live Gemini and offline FakeLLM."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel

from groundcheck.cost import CostTracker
from groundcheck.llm.cache import DiskLLMCache


class LLMResponse(BaseModel):
    """Normalized response returned by every LLMClient implementation."""

    text: str
    model: str
    input_tokens: int
    output_tokens: int
    token_source: Literal["api_usage_metadata", "estimated_chars_div_4"]
    latency_ms: float
    cached: bool = False
    is_fake: bool = False


class LLMClient(ABC):
    """Provider-agnostic interface for structured JSON generation with caching & cost tracking."""

    provider_name: str
    is_fake: bool

    def __init__(self, cache: DiskLLMCache | None = None, cost_tracker: CostTracker | None = None) -> None:
        self.cache = cache or DiskLLMCache()
        self.cost_tracker = cost_tracker or CostTracker()

    @abstractmethod
    def _call_api(
        self,
        *,
        model: str,
        prompt: str,
        system_instruction: str | None = None,
        response_schema: Any = None,
        temperature: float = 0.0,
        max_output_tokens: int = 512,
    ) -> LLMResponse:
        """Execute one uncached call to the backing provider."""

    def generate_json(
        self,
        *,
        model: str,
        prompt: str,
        system_instruction: str | None = None,
        response_schema: Any = None,
        temperature: float = 0.0,
        max_output_tokens: int = 512,
        cache_salt: str = "",
    ) -> LLMResponse:
        """Serve from disk cache if present; otherwise call provider, cache, and account."""
        schema_name = getattr(response_schema, "__name__", str(response_schema)) if response_schema else ""
        key = self.cache.make_key(
            provider=self.provider_name,
            model=model,
            prompt=prompt,
            system_instruction=system_instruction,
            params={
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
                "schema": schema_name,
                "salt": cache_salt,
            },
        )
        cached_payload = self.cache.get(key)
        if cached_payload is not None:
            resp = LLMResponse.model_validate({**cached_payload, "cached": True})
            self.cost_tracker.record_call(
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                token_source=resp.token_source,
                latency_ms=0.0,
                cached=True,
            )
            return resp

        resp = self._call_api(
            model=model,
            prompt=prompt,
            system_instruction=system_instruction,
            response_schema=response_schema,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        self.cache.set(key, resp.model_dump(mode="json"))
        self.cost_tracker.record_call(
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            token_source=resp.token_source,
            latency_ms=resp.latency_ms,
            cached=False,
        )
        return resp
