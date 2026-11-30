"""Sentence-transformer embedding wrapper with deterministic disk caching."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from groundcheck.schemas import EvidenceUnit


class Embedder(Protocol):
    """Protocol for text embedders returning L2-normalized float vectors."""

    model_name: str

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a sequence of strings into shape (N, D) float32 L2-normalized array."""
        ...


class SentenceTransformerEmbedder:
    """Lazy-loading wrapper around sentence-transformers with per-text disk cache."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        cache_dir: str | Path = ".cache/embeddings",
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.batch_size = batch_size
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            try:
                self._model = SentenceTransformer(
                    self.model_name,
                    device="cpu",
                    local_files_only=True,
                )
            except Exception:
                self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def _cache_path(self, text: str) -> Path:
        digest = hashlib.sha256(f"{self.model_name}::{text}".encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.npy"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return L2-normalized embeddings, loading cached vectors when present."""
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)

        vectors: list[np.ndarray | None] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_texts: list[str] = []

        for idx, text in enumerate(texts):
            path = self._cache_path(text)
            if path.exists():
                vectors[idx] = np.load(path)
            else:
                missing_indices.append(idx)
                missing_texts.append(text)

        if missing_texts:
            model = self._get_model()
            encoded = model.encode(
                missing_texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            encoded_arr = np.asarray(encoded, dtype=np.float32)
            for idx, vec, text in zip(missing_indices, encoded_arr, missing_texts):
                vectors[idx] = vec
                path = self._cache_path(text)
                tmp = path.with_suffix(".tmp.npy")
                np.save(tmp, vec)
                os.replace(tmp, path)

        return np.vstack([v for v in vectors if v is not None]).astype(np.float32)


def cosine_similarities(query_vec: np.ndarray, corpus_vecs: np.ndarray) -> np.ndarray:
    """Compute cosine similarities between one vector (D,) and matrix (N, D)."""
    if corpus_vecs.size == 0:
        return np.zeros((0,), dtype=np.float32)
    q = query_vec / (np.linalg.norm(query_vec) + 1e-12)
    norms = np.linalg.norm(corpus_vecs, axis=1, keepdims=True) + 1e-12
    c = corpus_vecs / norms
    return (c @ q).astype(np.float32)


def populate_unit_embeddings(units: list[EvidenceUnit], embedder: Embedder) -> list[EvidenceUnit]:
    """Ensure every EvidenceUnit has its embedding populated."""
    missing = [u for u in units if u.embedding is None]
    if not missing:
        return units
    vecs = embedder.embed([u.text for u in missing])
    for unit, vec in zip(missing, vecs):
        unit.embedding = vec.tolist()
    return units
