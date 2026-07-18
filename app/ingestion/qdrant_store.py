"""
Qdrant collection management.

The collection carries two named vectors on the same points:
- "dense": semantic embedding (BAAI/bge-small-en-v1.5 by default)
- "sparse": BM25-style term-frequency embedding (Qdrant/bm25)

Both were planned from Phase 1 (dense was named up front for exactly
this reason). Hybrid search fuses the two via Qdrant's native RRF —
see app/retrieval/hybrid_search.py.
"""

import uuid

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.config import settings
from app.core.logging import get_logger
from app.ingestion.chunker import Chunk
from app.retrieval.sparse_embedder import SparseVector

logger = get_logger(__name__)

_client: QdrantClient | None = None


def get_qdrant_client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)
    return _client


def ensure_collection(dim: int) -> None:
    client = get_qdrant_client()
    existing = [c.name for c in client.get_collections().collections]
    if settings.qdrant_collection in existing:
        return

    client.create_collection(
        collection_name=settings.qdrant_collection,
        vectors_config={
            "dense": qmodels.VectorParams(size=dim, distance=qmodels.Distance.COSINE),
        },
        sparse_vectors_config={
            "sparse": qmodels.SparseVectorParams(
                index=qmodels.SparseIndexParams(on_disk=False)
            ),
        },
    )
    logger.info(
        "Created Qdrant collection '%s' (dense dim=%d, sparse=bm25)",
        settings.qdrant_collection,
        dim,
    )


def upsert_chunks(
    document_id: str,
    filename: str,
    chunks: list[Chunk],
    dense_vectors: list[list[float]],
    sparse_vectors: list[SparseVector],
) -> None:
    """Upsert one point per chunk, payload carries everything needed to
    reconstruct a citation (document, page range) without a DB join."""
    if not (len(chunks) == len(dense_vectors) == len(sparse_vectors)):
        raise ValueError("chunks, dense_vectors, and sparse_vectors must be the same length")

    client = get_qdrant_client()
    points = [
        qmodels.PointStruct(
            id=str(uuid.uuid4()),
            vector={
                "dense": dense_vec,
                "sparse": qmodels.SparseVector(
                    indices=sparse_vec.indices, values=sparse_vec.values
                ),
            },
            payload={
                "document_id": document_id,
                "filename": filename,
                "chunk_index": chunk.chunk_index,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "text": chunk.text,
            },
        )
        for chunk, dense_vec, sparse_vec in zip(
            chunks, dense_vectors, sparse_vectors, strict=True
        )
    ]
    client.upsert(collection_name=settings.qdrant_collection, points=points)
    logger.info("Upserted %d chunks for document %s", len(points), document_id)


def delete_document(document_id: str) -> None:
    """Remove all vectors for a document — used on re-upload or cleanup."""
    client = get_qdrant_client()
    client.delete(
        collection_name=settings.qdrant_collection,
        points_selector=qmodels.FilterSelector(
            filter=qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="document_id", match=qmodels.MatchValue(value=document_id)
                    )
                ]
            )
        ),
    )