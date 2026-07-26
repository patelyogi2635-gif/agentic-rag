"""Shared state passed between LangGraph nodes."""

from typing import Literal, TypedDict

from app.retrieval.hybrid_search import RetrievedChunk


class WebResult(TypedDict):
    title: str
    url: str
    content: str


class AgentState(TypedDict, total=False):
    query: str
    document_ids: list[str] | None  # optional scope filter
    session_id: str  # short-term memory key (per conversation)
    user_id: str  # long-term memory key (per person, across sessions)

    chat_history: list[dict]  # recent turns from Redis, oldest-first
    memory_facts: list[str]  # relevant durable facts from Mem0
    search_query: str  # query rewritten standalone for retrieval, if needed
    search_query: str  # query rewritten standalone for retrieval, if needed

    route: Literal["rag", "web", "hybrid"]
    route_reasoning: str

    document_chunks: list[RetrievedChunk]
    web_results: list[WebResult]

    answer: str
    memory_saved: bool  # set by save_memory_node — LangGraph requires every node to write at least one key