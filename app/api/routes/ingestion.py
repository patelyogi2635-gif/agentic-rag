"""Upload and ingestion-status endpoints.

Upload is deliberately "dumb and fast": validate, persist the file,
write a PENDING row, enqueue the Celery task, return. All real work
happens off the request path.
"""

import os
import uuid

from fastapi import APIRouter, HTTPException, UploadFile
from sqlalchemy import select

from app.config import settings
from app.core.logging import get_logger
from app.db.models import Document, DocumentStatus
from app.db.postgres import SessionLocal
from app.schemas.ingestion import DocumentStatusResponse, DocumentUploadResponse
from app.workers.tasks import ingest_document_task

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])
logger = get_logger(__name__)

MAX_UPLOAD_BYTES = settings.max_upload_mb * 1024 * 1024


@router.post("", response_model=list[DocumentUploadResponse], status_code=202)
async def upload_documents(files: list[UploadFile]) -> list[DocumentUploadResponse]:
    if not files:
        raise HTTPException(400, "No files provided")

    os.makedirs(settings.upload_dir, exist_ok=True)
    responses: list[DocumentUploadResponse] = []

    async with SessionLocal() as session:
        for file in files:
            if not file.filename or not file.filename.lower().endswith(".pdf"):
                raise HTTPException(400, f"Only PDF files are supported: {file.filename}")

            contents = await file.read()
            if len(contents) > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    400, f"{file.filename} exceeds {settings.max_upload_mb}MB limit"
                )

            document_id = str(uuid.uuid4())
            dest_path = os.path.join(settings.upload_dir, f"{document_id}.pdf")
            with open(dest_path, "wb") as f:
                f.write(contents)

            doc = Document(
                id=document_id,
                filename=file.filename,
                file_path=dest_path,
                status=DocumentStatus.PENDING,
            )
            session.add(doc)
            await session.commit()

            ingest_document_task.delay(document_id, file.filename, dest_path)
            logger.info("Queued ingestion for %s (%s)", file.filename, document_id)

            responses.append(
                DocumentUploadResponse(
                    document_id=document_id,
                    filename=file.filename,
                    status=DocumentStatus.PENDING,
                )
            )

    return responses


@router.get("/{document_id}/status", response_model=DocumentStatusResponse)
async def get_document_status(document_id: str) -> DocumentStatusResponse:
    async with SessionLocal() as session:
        result = await session.execute(select(Document).where(Document.id == document_id))
        doc = result.scalar_one_or_none()
        if doc is None:
            raise HTTPException(404, "Document not found")

        return DocumentStatusResponse(
            document_id=doc.id,
            filename=doc.filename,
            status=doc.status,
            chunk_count=doc.chunk_count,
            error_message=doc.error_message,
        )
