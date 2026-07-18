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

    route: Literal["rag", "web", "hybrid"]
    route_reasoning: str

    document_chunks: list[RetrievedChunk]
    web_results: list[WebResult]

    answer: str