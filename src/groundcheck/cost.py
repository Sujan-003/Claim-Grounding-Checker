"""Thread-safe LLM call, token, cache-hit, and latency accounting."""

from __future__ import annotations

import threading
from typing import Literal

from groundcheck.schemas import CostSummary


def estimate_tokens(text: str) -> int:
    """Rough fallback token estimate when provider metadata is unavailable."""
    if not text:
        return 0
    return max(1, len(text) // 4)


class CostTracker:
    """Accumulates LLM usage across a pipeline or evaluation run."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._llm_calls = 0
        self._cache_hits = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._total_latency_ms = 0.0
        self._sources: set[Literal["api_usage_metadata", "estimated_chars_div_4"]] = set()

    def record_call(
        self,
        *,
        input_tokens: int,
        output_tokens: int,
        token_source: Literal["api_usage_metadata", "estimated_chars_div_4"],
        latency_ms: float,
        cached: bool,
    ) -> None:
        """Record one LLM request (incrementing llm_calls only on uncached calls)."""
        with self._lock:
            if cached:
                self._cache_hits += 1
            else:
                self._llm_calls += 1
                self._input_tokens += input_tokens
                self._output_tokens += output_tokens
                self._total_latency_ms += latency_ms
                self._sources.add(token_source)

    def summary(self) -> CostSummary:
        """Return an immutable snapshot of accounted usage."""
        with self._lock:
            if not self._sources:
                source: Literal["api_usage_metadata", "estimated_chars_div_4", "mixed", "none"] = "none"
            elif len(self._sources) == 1:
                source = next(iter(self._sources))
            else:
                source = "mixed"

            return CostSummary(
                llm_calls=self._llm_calls,
                cache_hits=self._cache_hits,
                input_tokens=self._input_tokens,
                output_tokens=self._output_tokens,
                token_source=source,
                total_latency_ms=round(self._total_latency_ms, 2),
            )

    def reset(self) -> None:
        """Reset all counters for a new run."""
        with self._lock:
            self._llm_calls = 0
            self._cache_hits = 0
            self._input_tokens = 0
            self._output_tokens = 0
            self._total_latency_ms = 0.0
            self._sources.clear()
