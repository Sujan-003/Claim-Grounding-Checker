"""Gemini LLM client built on the official google-genai SDK."""

from __future__ import annotations

import logging
import os
import random
import threading
import time
from email.utils import parsedate_to_datetime
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from groundcheck.cost import CostTracker, estimate_tokens
from groundcheck.llm.base import LLMClient, LLMResponse
from groundcheck.llm.cache import DiskLLMCache

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def _parse_retry_after(error: errors.APIError) -> float | None:
    """Extract Retry-After delay in seconds from APIError HTTP response headers if present."""
    resp = getattr(error, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else None
    if not headers:
        return None
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        try:
            dt = parsedate_to_datetime(str(raw))
            return max(0.0, dt.timestamp() - time.time())
        except (TypeError, ValueError):
            return None


class GeminiClient(LLMClient):
    """Thread-safe, rate-limited, disk-cached Gemini client."""

    provider_name = "gemini"
    is_fake = False

    def __init__(
        self,
        *,
        api_key: str | None = None,
        concurrency: int = 2,
        max_retries: int = 5,
        base_backoff_seconds: float = 1.0,
        max_backoff_seconds: float = 60.0,
        cache: DiskLLMCache | None = None,
        cost_tracker: CostTracker | None = None,
    ) -> None:
        super().__init__(cache=cache, cost_tracker=cost_tracker)
        load_dotenv(override=False)
        resolved_key = api_key or os.environ.get("GEMINI_API_KEY", "").strip()
        if not resolved_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to .env or select the offline FakeLLM provider."
            )
        self._client = genai.Client(
            api_key=resolved_key,
            http_options=types.HttpOptions(
                timeout=30_000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        self._semaphore = threading.Semaphore(concurrency)
        self._max_retries = max_retries
        self._base_backoff = base_backoff_seconds
        self._max_backoff = max_backoff_seconds
        self.total_retries = 0
        self.rate_limit_retries = 0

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
        config_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "response_mime_type": "application/json",
        }
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        if response_schema is not None:
            config_kwargs["response_schema"] = response_schema

        gen_config = types.GenerateContentConfig(**config_kwargs)

        last_err: Exception | None = None
        for attempt in range(self._max_retries + 1):
            start = time.perf_counter()
            try:
                with self._semaphore:
                    response = self._client.models.generate_content(
                        model=model,
                        contents=prompt,
                        config=gen_config,
                    )
                latency_ms = (time.perf_counter() - start) * 1000.0
                text = response.text or ""
                usage = getattr(response, "usage_metadata", None)
                in_tok = getattr(usage, "prompt_token_count", None) if usage else None
                out_tok = getattr(usage, "candidates_token_count", None) if usage else None
                if in_tok is not None and out_tok is not None:
                    token_source = "api_usage_metadata"
                    input_tokens = int(in_tok)
                    output_tokens = int(out_tok)
                else:
                    token_source = "estimated_chars_div_4"
                    input_tokens = estimate_tokens((system_instruction or "") + prompt)
                    output_tokens = estimate_tokens(text)

                return LLMResponse(
                    text=text,
                    model=model,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    token_source=token_source,
                    latency_ms=latency_ms,
                    cached=False,
                    is_fake=False,
                )
            except errors.APIError as exc:
                last_err = exc
                status = getattr(exc, "code", None)
                if status not in _RETRYABLE_STATUS_CODES or attempt >= self._max_retries:
                    raise
                retry_after = _parse_retry_after(exc)
                self.total_retries += 1
                if status == 429:
                    self.rate_limit_retries += 1
                exp_delay = min(self._max_backoff, self._base_backoff * (2**attempt))
                jitter = random.uniform(0.0, 0.25 * exp_delay)
                delay = min(self._max_backoff, max(retry_after or 0.0, exp_delay + jitter))
                logger.warning("Gemini API status %s; retrying in %.2fs (attempt %d)", status, delay, attempt + 1)
                time.sleep(delay)

        raise RuntimeError("Gemini request failed after retries") from last_err


def list_available_models(*, api_key: str | None = None) -> list[dict[str, Any]]:
    """Query the Gemini SDK models.list() endpoint and return normalized model metadata."""
    load_dotenv(override=False)
    resolved_key = api_key or os.environ.get("GEMINI_API_KEY", "").strip()
    if not resolved_key:
        raise RuntimeError("GEMINI_API_KEY is not set in environment or .env.")
    client = genai.Client(api_key=resolved_key)
    out: list[dict[str, Any]] = []
    for m in client.models.list():
        raw_name = getattr(m, "name", "") or ""
        short_name = raw_name.removeprefix("models/")
        out.append(
            {
                "name": short_name,
                "raw_name": raw_name,
                "display_name": getattr(m, "display_name", "") or "",
                "supported_actions": list(getattr(m, "supported_actions", None) or []),
            }
        )
    return out

