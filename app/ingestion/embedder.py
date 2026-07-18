"""
Pluggable embedding provider.

Phase 1 ships a local sentence-transformers backend so the project runs
with zero API keys. An OpenAI (or Cohere) backend can be dropped in later
by implementing the same `Embedder` protocol — nothing else in the
pipeline needs to change.
"""

from functools import lru_cache
from typing import Protocol

from app.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class LocalEmbedder:
    """sentence-transformers backend — runs on CPU, no external API calls."""

    def __init__(self, model_name: str, dim: int):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self.dim = dim
        logger.info("Loaded local embedding model: %s (dim=%d)", model_name, dim)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return vectors.tolist()


class OpenAIEmbedder:
    """Placeholder for Phase 2 — wired up once API-key-based config lands."""

    def __init__(self, model_name: str, dim: int):
        raise NotImplementedError(
            "OpenAI embedding provider is planned for Phase 2. "
            "Set EMBEDDING_PROVIDER=local for now."
        )

    def embed(self, texts: list[str]) -> list[list[float]]:  # pragma: no cover
        raise NotImplementedError


@lru_cache
def get_embedder() -> Embedder:
    """Cached so the model loads once per process, not once per request."""
    if settings.embedding_provider == "local":
        return LocalEmbedder(settings.embedding_model, settings.embedding_dim)
    if settings.embedding_provider == "openai":
        return OpenAIEmbedder(settings.embedding_model, settings.embedding_dim)
    raise ValueError(f"Unknown embedding provider: {settings.embedding_provider}")
