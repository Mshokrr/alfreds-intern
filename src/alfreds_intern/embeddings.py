"""Embeddings: turn text into vectors so we can compare meaning.

An embedding model maps a text to a fixed-length list of numbers (384 here): its
coordinates on a "map of meaning". Texts that mean similar things land close together,
so finding relevant text becomes geometry: embed the question, then measure how close
it is to each candidate with cosine similarity (1.0 = same direction, ~0 = unrelated).

The model runs wherever the app runs, via fastembed (an open-source BAAI model,
downloaded once): on your Mac when indexing, and on Vercel when answering questions.
The same model must embed both your notes and the questions, or the vectors won't
be on the same map.
"""

import os
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class EmbeddingsUnavailable(Exception):
    """fastembed isn't installed, or the model couldn't be loaded."""


class Embedder(Protocol):
    model_name: str

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray: ...  # shape (n, dim), unit length
    def embed_query(self, text: str) -> np.ndarray: ...                 # shape (dim,), unit length


def _unit(vectors: np.ndarray) -> np.ndarray:
    """Scale vectors to length 1, so cosine similarity is just a dot product."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


class FastEmbedEmbedder:
    def __init__(self, model_name: str | None = None) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as err:
            raise EmbeddingsUnavailable("fastembed isn't installed. Run: uv sync") from err
        self.model_name = model_name or os.getenv("ALFRED_EMBED_MODEL", DEFAULT_MODEL)
        default_cache = (
            "/tmp/fastembed"  # Vercel: only /tmp is writable, so the model is re-downloaded after a cold start
            if os.getenv("VERCEL")
            else str(Path.home() / ".cache" / "alfreds-intern" / "fastembed")
        )
        cache = os.getenv("ALFRED_EMBED_CACHE", default_cache)
        try:
            # The first run downloads the model (~70 MB) into the cache; after that it loads from disk.
            self.model = TextEmbedding(self.model_name, cache_dir=cache)
        except Exception as err:  # noqa: BLE001 - download or load failures
            raise EmbeddingsUnavailable(f"Couldn't load {self.model_name}: {err}") from err

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        # "Passages" are the things being searched (later: chunks of your notes).
        return _unit(np.array(list(self.model.passage_embed(list(texts)))))

    def embed_query(self, text: str) -> np.ndarray:
        # Queries get embedded slightly differently: bge models prefix them with
        # "Represent this sentence for searching relevant passages:" to place
        # questions near their answers, not near other questions.
        return _unit(np.array(next(iter(self.model.query_embed(text)))))


@lru_cache
def get_embedder() -> Embedder:
    return FastEmbedEmbedder()


def similarity_matrix(texts: Sequence[str], embedder: Embedder) -> np.ndarray:
    """Cosine similarity of every text with every other text."""
    vectors = embedder.embed_passages(texts)
    return vectors @ vectors.T


def search(query: str, candidates: Sequence[str], embedder: Embedder) -> list[tuple[float, str]]:
    """Rank candidates by how close their meaning is to the query, best first."""
    scores = embedder.embed_passages(candidates) @ embedder.embed_query(query)
    return sorted(((float(s), c) for s, c in zip(scores, candidates)), reverse=True)
