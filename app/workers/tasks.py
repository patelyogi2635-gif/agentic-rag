"""
Celery task: runs the ingestion pipeline and updates document status.

Celery tasks are sync by nature; the DB layer is async (SQLAlchemy
asyncio). Each task run uses exactly ONE asyncio.run() call — not one
per status update. Multiple asyncio.run() calls in the same task create
multiple event loops, and on Windows (ProactorEventLoop) an asyncpg
connection opened under one loop cannot be reused once that loop closes,
which raises `'NoneType' object has no attribute 'send'` on the next
call. The engine is also disposed at the end of every task so the next
task (which gets a fresh loop) never touches a pooled connection tied to
a dead loop. This matters on Windows; on Linux/Docker it was already
harmless, so this fix is safe everywhere.
"""

import asyncio

from sqlalchemy import update

from app.core.logging import configure_logging, get_logger
from app.db.models import Document, DocumentStatus
from app.db.postgres import engine, session_scope
from app.ingestion.parser import PDFParseError
from app.ingestion.pipeline import ingest_document
from app.workers.celery_app import celery_app

configure_logging()
logger = get_logger(__name__)


async def _set_status(
    document_id: str,
    status: DocumentStatus,
    chunk_count: int | None = None,
    error_message: str | None = None,
) -> None:
    async with session_scope() as session:
        values: dict = {"status": status}
        if chunk_count is not None:
            values["chunk_count"] = chunk_count
        if error_message is not None:
            values["error_message"] = error_message
        await session.execute(
            update(Document).where(Document.id == document_id).values(**values)
        )


class _RetryableIngestionError(Exception):
    """Wraps an unexpected ingestion error so the sync Celery layer can
    decide whether to retry, after the async work has already finished."""


async def _run_ingestion(document_id: str, filename: str, file_path: str) -> None:
    """Everything DB- and pipeline-related for one task, under a single
    event loop. `ingest_document` is CPU/IO-bound sync code (PDF parsing,
    local embedding model) — run it in a thread so it doesn't block the
    loop that's also handling the DB calls.

    engine.dispose() runs in the `finally` here — INSIDE this same
    coroutine/loop, not in a separate asyncio.run() afterward. Disposing
    from a different loop is exactly the bug this function exists to
    avoid: it would try to close a connection whose socket belongs to a
    loop that's already gone, hitting the same Windows Proactor error on
    the cleanup path instead of the status-write path.
    """
    try:
        await _set_status(document_id, DocumentStatus.PROCESSING)

        try:
            result = await asyncio.to_thread(
                ingest_document, document_id, filename, file_path
            )
        except PDFParseError as exc:
            logger.error("Ingestion failed for %s: %s", document_id, exc)
            await _set_status(document_id, DocumentStatus.FAILED, error_message=str(exc))
            return  # don't retry — the PDF itself is the problem
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected error ingesting %s", document_id)
            # Re-raise as a distinct type so the sync wrapper can tell
            # "should retry" apart from "already handled".
            raise _RetryableIngestionError(str(exc)) from exc

        await _set_status(document_id, DocumentStatus.READY, chunk_count=result.chunk_count)
    finally:
        await engine.dispose()


@celery_app.task(name="ingest_document_task", bind=True, max_retries=2)
def ingest_document_task(self, document_id: str, filename: str, file_path: str) -> None:
    try:
        asyncio.run(_run_ingestion(document_id, filename, file_path))
    except _RetryableIngestionError as exc:
        if self.request.retries < self.max_retries:
            raise self.retry(exc=exc, countdown=10) from exc
        # Final attempt exhausted — this status write gets its own fresh
        # loop, which is fine: engine.dispose() above already guaranteed
        # no stale connections are hanging around to conflict with it.
        asyncio.run(
            _set_status(document_id, DocumentStatus.FAILED, error_message=str(exc))
        )