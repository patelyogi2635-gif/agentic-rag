"""
Sparse embedder for hybrid search.

BM25-style sparse vectors capture exact-term/keyword matches — the thing
dense embeddings are comparatively weak at (product codes, names, exact
phrases). Qdrant fuses dense + sparse results via RRF at query time, so
neither has to be "the" answer on its own.

Uses FastEmbed's sparse model rather than a plain BM25 implementation
because it plugs directly into Qdrant's SparseVector format with no glue
code, and doesn't require fitting a corpus-wide IDF table up front.
"""

from dataclasses import dataclass
from functools import lru_cache

from app.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class SparseVector:
    indices: list[int]
    values: list[float]


class SparseEmbedder:
    def __init__(self, model_name: str):
        from fastembed import SparseTextEmbedding

        self._model = SparseTextEmbedding(model_name=model_name)
        logger.info("Loaded sparse embedding model: %s", model_name)

    def embed(self, texts: list[str]) -> list[SparseVector]:
        results = list(self._model.embed(texts))
        return [
            SparseVector(indices=r.indices.tolist(), values=r.values.tolist())
            for r in results
        ]

    def embed_query(self, text: str) -> SparseVector:
        return self.embed([text])[0]


@lru_cache
def get_sparse_embedder() -> SparseEmbedder:
    """Cached so the model loads once per process."""
    return SparseEmbedder(settings.sparse_embedding_model)