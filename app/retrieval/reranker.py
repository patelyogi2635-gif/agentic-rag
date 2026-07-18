"""
Cross-encoder reranker.

Hybrid search (dense + sparse + RRF) is good at *recall* — getting the
right chunks into the candidate set. A cross-encoder is much better at
*precision* — scoring query-chunk relevance directly, since it attends
over both texts jointly instead of comparing independent embeddings.
Running it only on the top `fetch_k` hybrid candidates (not the whole
collection) keeps it cheap.
"""

from functools import lru_cache

from app.config import settings
from app.core.logging import get_logger
from app.retrieval.hybrid_search import RetrievedChunk

logger = get_logger(__name__)


@lru_cache
def _get_cross_encoder():
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(settings.reranker_model)
    logger.info("Loaded reranker model: %s", settings.reranker_model)
    return model


def rerank(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Re-scores and re-sorts chunks by query-relevance, returns top_k."""
    if not chunks:
        return []

    top_k = top_k or settings.retrieval_top_k
    encoder = _get_cross_encoder()

    pairs = [(query, chunk.text) for chunk in chunks]
    scores = encoder.predict(pairs)

    reranked = [
        RetrievedChunk(
            text=chunk.text,
            document_id=chunk.document_id,
            filename=chunk.filename,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            score=float(score),
        )
        for chunk, score in zip(chunks, scores, strict=True)
    ]
    reranked.sort(key=lambda c: c.score, reverse=True)
    return reranked[:top_k]