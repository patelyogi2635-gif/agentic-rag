"""
Q&A endpoints: non-streaming (structured JSON, easy to test/debug) and
SSE streaming (for a real chat UI).

Both paths go through the same agent nodes — router, retrieval, memory —
so routing and citation behavior are identical between them. Only the
final synthesis step differs: one path calls the graph's `synthesize`
node (blocking, full answer at once), the other calls
`stream_with_fallback` directly and yields tokens as they arrive.
"""

import asyncio
import json
import uuid
from collections.abc import AsyncGenerator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.agent.graph import run_agent
from app.agent.memory_nodes import load_memory_node, save_memory_node
from app.agent.retrieval_node import retrieve_documents_node
from app.agent.router import route_selector, router_node
from app.agent.synthesis import build_synthesis_messages
from app.agent.llm import stream_with_fallback
from app.agent.web_search_node import search_web_node
from app.config import settings
from app.core.logging import get_logger
from app.schemas.chat import ChatRequest, ChatResponse, SourceChunk, WebSource
from app.agent.query_rewrite import contextualize_query_node
from langfuse.decorators import langfuse_context, observe

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])
logger = get_logger(__name__)


def _resolve_ids(request: ChatRequest) -> tuple[str, str]:
    session_id = request.session_id or str(uuid.uuid4())
    user_id = request.user_id or settings.default_user_id
    return session_id, user_id


@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    session_id, user_id = _resolve_ids(request)
    logger.info(
        "Chat query: %r (session=%s, user=%s, document_ids=%s)",
        request.query,
        session_id,
        user_id,
        request.document_ids,
    )

    # run_agent is blocking (LLM calls, embedding, reranking all synchronous
    # under the hood) — running it directly here would freeze FastAPI's
    # event loop for the whole request, so every other request queues
    # behind it. to_thread hands it to the thread pool instead.
    result = await asyncio.to_thread(
        run_agent,
        query=request.query,
        document_ids=request.document_ids,
        session_id=session_id,
        user_id=user_id,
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
        session_id=session_id,
    )


@observe(name="agent_run_stream")
def _run_pre_synthesis(state: dict) -> dict:
    """Everything the graph does before synthesize_node, run as plain
    function calls rather than through the compiled StateGraph.

    Token-level streaming through LangGraph's own stream/astream_events
    API is possible but substantially more complex to get right for a
    fan-out (rag/web/hybrid) graph like this one. Calling the same node
    functions directly — router, then whichever retrieval node(s) the
    route selects — keeps the routing/retrieval logic as the single
    source of truth (no duplicated logic, only duplicated orchestration)
    while keeping this endpoint simple enough to trust.

    Decorated as its own trace root (mirroring run_agent's non-streaming
    trace) since the streaming path never calls run_agent — synthesis
    itself streams token-by-token below via stream_with_fallback rather
    than going through synthesize_node, so this is the only place a
    session_id/user_id tag can be attached for the whole request.
    """
    langfuse_context.update_current_trace(
        session_id=state.get("session_id"),
        user_id=state.get("user_id"),
        input={"query": state["query"]},
    )
    state.update(load_memory_node(state))
    state.update(contextualize_query_node(state))
    state.update(router_node(state))

    next_nodes = route_selector(state)
    if "retrieve_documents" in next_nodes:
        state.update(retrieve_documents_node(state))
    if "search_web" in next_nodes:
        state.update(search_web_node(state))

    langfuse_context.update_current_trace(tags=[state.get("route", "unknown")])
    return state


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def _stream_answer(request: ChatRequest, session_id: str, user_id: str) -> AsyncGenerator[str, None]:
    state: dict = {
        "query": request.query,
        "document_ids": request.document_ids,
        "session_id": session_id,
        "user_id": user_id,
    }

    # Routing + retrieval happen before any tokens are sent — the client
    # sees a short pause here, then a fast stream of the actual answer.
    state = await asyncio.to_thread(_run_pre_synthesis, state)

    yield _sse(
        "routing",
        {"route": state.get("route"), "reasoning": state.get("route_reasoning")},
    )

    messages = build_synthesis_messages(state)
    if messages is None:
        answer = "I couldn't find any relevant information to answer that."
        yield _sse("token", {"text": answer})
        state["answer"] = answer
    else:
        import queue

        q: queue.Queue = queue.Queue()
        SENTINEL = object()

        def _produce():
            try:
                for piece in stream_with_fallback(messages):
                    q.put(piece)
            finally:
                q.put(SENTINEL)

        producer_future = asyncio.ensure_future(asyncio.to_thread(_produce))

        full_answer = []
        while True:
            piece = await asyncio.to_thread(q.get)
            if piece is SENTINEL:
                break
            full_answer.append(piece)
            yield _sse("token", {"text": piece})

        await producer_future
        state["answer"] = "".join(full_answer)

    document_sources = [
        {
            "filename": c.filename,
            "page_start": c.page_start,
            "page_end": c.page_end,
            "score": c.score,
        }
        for c in state.get("document_chunks", [])
    ]
    web_sources = [
        {"title": r["title"], "url": r["url"]} for r in state.get("web_results", [])
    ]
    yield _sse(
        "done",
        {
            "document_sources": document_sources,
            "web_sources": web_sources,
            "session_id": session_id,
        },
    )

    # Persist the finished answer after the stream completes — same
    # save_memory_node the non-streaming graph path uses.
    await asyncio.to_thread(save_memory_node, state)


@router.post("/stream")
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    session_id, user_id = _resolve_ids(request)
    logger.info(
        "Streaming chat query: %r (session=%s, user=%s)", request.query, session_id, user_id
    )
    return StreamingResponse(
        _stream_answer(request, session_id, user_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )