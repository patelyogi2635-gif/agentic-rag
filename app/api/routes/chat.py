"""
Q&A endpoint. Non-streaming for now — Phase 3 upgrades this to SSE once
memory/session state exists. The full agent decision (route + sources)
is returned in the response so you can see routing behavior while
testing, ahead of Phase 4's proper Langfuse tracing.
"""

import asyncio

from fastapi import APIRouter

from app.agent.graph import run_agent
from app.core.logging import get_logger
from app.schemas.chat import ChatRequest, ChatResponse, SourceChunk, WebSource

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])
logger = get_logger(__name__)


@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    logger.info("Chat query: %r (document_ids=%s)", request.query, request.document_ids)

    # run_agent is blocking (LLM calls, embedding, reranking all synchronous
    # under the hood) — running it directly here would freeze FastAPI's
    # event loop for the whole request, so every other request queues
    # behind it. to_thread hands it to the thread pool instead.
    result = await asyncio.to_thread(
        run_agent, query=request.query, document_ids=request.document_ids
    )

    document_sources = [
        SourceChunk(
            filename=chunk.filename,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            score=chunk.score,
        )
        for chunk in result.get("document_chunks", [])
    ]
    web_sources = [
        WebSource(title=r["title"], url=r["url"])
        for r in result.get("web_results", [])
    ]

    return ChatResponse(
        answer=result.get("answer", ""),
        route=result.get("route", ""),
        route_reasoning=result.get("route_reasoning", ""),
        document_sources=document_sources,
        web_sources=web_sources,
    )