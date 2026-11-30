"""Deterministic disk cache for LLM responses."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


class DiskLLMCache:
    """Stores serialized LLM responses on disk keyed by hash(model + prompt + params)."""

    def __init__(self, cache_dir: str | Path = ".cache/llm") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def make_key(
        *,
        provider: str,
        model: str,
        prompt: str,
        system_instruction: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> str:
        """Compute deterministic SHA-256 cache key."""
        payload = json.dumps(
            {
                "provider": provider,
                "model": model,
                "prompt": prompt,
                "system_instruction": system_instruction or "",
                "params": params or {},
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        """Return cached payload dict if present, else None."""
        path = self._path(key)
        if not path.exists():
            return None
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def set(self, key: str, payload: dict[str, Any]) -> None:
        """Atomically write cached response payload to disk."""
        path = self._path(key)
        tmp = path.with_suffix(".tmp.json")
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
