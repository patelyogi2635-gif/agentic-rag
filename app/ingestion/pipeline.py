"""
Ingestion pipeline: parse -> chunk -> embed -> upsert.

This is the single function the Celery task calls. Keeping orchestration
here (separate from the Celery task itself) means the pipeline is
directly unit-testable without spinning up Celery/Redis.
"""

from dataclasses import dataclass

from app.core.logging import get_logger
from app.ingestion.chunker import chunk_pages
from app.ingestion.embedder import get_embedder
from app.ingestion.parser import PDFParseError, parse_pdf
from app.ingestion.qdrant_store import ensure_collection, upsert_chunks
from app.retrieval.sparse_embedder import get_sparse_embedder

logger = get_logger(__name__)


@dataclass(frozen=True)
class IngestionResult:
    chunk_count: int


def ingest_document(document_id: str, filename: str, file_path: str) -> IngestionResult:
    """Runs synchronously inside a Celery worker process.

    Raises PDFParseError or embedding/store errors on failure — the
    caller (Celery task) is responsible for catching these and writing
    the FAILED status + error_message to Postgres.
    """
    logger.info("Starting ingestion for document %s (%s)", document_id, filename)

    pages = parse_pdf(file_path)
    chunks = chunk_pages(pages)
    if not chunks:
        raise PDFParseError(f"No chunks produced for {filename}")

    embedder = get_embedder()
    sparse_embedder = get_sparse_embedder()
    ensure_collection(dim=embedder.dim)

    texts = [c.text for c in chunks]
    dense_vectors = embedder.embed(texts)
    sparse_vectors = sparse_embedder.embed(texts)

    upsert_chunks(
        document_id=document_id,
        filename=filename,
        chunks=chunks,
        dense_vectors=dense_vectors,
        sparse_vectors=sparse_vectors,
    )

    logger.info("Finished ingestion for document %s: %d chunks", document_id, len(chunks))
    return IngestionResult(chunk_count=len(chunks))