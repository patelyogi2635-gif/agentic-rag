"""
Hybrid retrieval: dense + sparse candidates fused with Qdrant's native
Reciprocal Rank Fusion (RRF), via the Query API's prefetch mechanism.

No manual RRF math here — Qdrant does the fusion server-side. This
module just builds the two prefetch queries and shapes the response.
"""

from dataclasses import dataclass

from qdrant_client.http import models as qmodels

from app.config import settings
from app.core.logging import get_logger
from app.ingestion.embedder import get_embedder
from app.ingestion.qdrant_store import get_qdrant_client
from app.retrieval.sparse_embedder import get_sparse_embedder

logger = get_logger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    document_id: str
    filename: str
    page_start: int
    page_end: int
    score: float


def hybrid_search(
    query: str,
    document_ids: list[str] | None = None,
    fetch_k: int | None = None,
) -> list[RetrievedChunk]:
    """Runs dense + sparse search in one round trip, fused via RRF.

    document_ids, if given, restricts the search to those documents
    (e.g. "only answer from the PDFs the user just uploaded").
    """
    fetch_k = fetch_k or settings.retrieval_fetch_k
    client = get_qdrant_client()

    dense_vector = get_embedder().embed([query])[0]
    sparse_vector = get_sparse_embedder().embed_query(query)

    query_filter = None
    if document_ids:
        query_filter = qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="document_id", match=qmodels.MatchAny(any=document_ids)
                )
            ]
        )

    result = client.query_points(
        collection_name=settings.qdrant_collection,
        prefetch=[
            qmodels.Prefetch(
                query=dense_vector,
                using="dense",
                filter=query_filter,
                limit=fetch_k,
            ),
            qmodels.Prefetch(
                query=qmodels.SparseVector(
                    indices=sparse_vector.indices, values=sparse_vector.values
                ),
                using="sparse",
                filter=query_filter,
                limit=fetch_k,
            ),
        ],
        query=qmodels.FusionQuery(fusion=qmodels.Fusion.RRF),
        limit=fetch_k,
        with_payload=True,
    )

    chunks = [
        RetrievedChunk(
            text=point.payload["text"],
            document_id=point.payload["document_id"],
            filename=point.payload["filename"],
            page_start=point.payload["page_start"],
            page_end=point.payload["page_end"],
            score=point.score,
        )
        for point in result.points
    ]
    logger.info("Hybrid search for %r returned %d chunks", query[:80], len(chunks))
    return chunks