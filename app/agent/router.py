"""
Router node.

A small structured-output LLM call classifies the query rather than
using keyword heuristics — "what does the report say about latency,
and how does that compare to industry benchmarks" needs both sources,
and no keyword list captures that reliably.
"""

from typing import Literal

from langchain_core.messages import SystemMessage
from pydantic import BaseModel, Field

from app.agent.llm import invoke_structured_with_fallback
from app.agent.state import AgentState
from app.core.logging import get_logger
from langfuse.decorators import observe

logger = get_logger(__name__)

ROUTER_SYSTEM_PROMPT = """You route a user's question to one of three sources:

- "rag": the question is about content in the user's uploaded document(s) \
only — e.g. "what does section 3 say", "summarize the report".
- "web": the question needs current/external information the documents \
wouldn't contain — e.g. "what's the latest news on X", general knowledge \
questions unrelated to any document.
- "hybrid": the question needs both — e.g. "how does the report's approach \
compare to current industry practice", or when it's ambiguous whether the \
documents alone would answer it.

Default to "rag" when the user's phrasing suggests they're asking about \
"the document"/"the report"/"this PDF". Default to "hybrid" when unsure."""


class RouteDecision(BaseModel):
    route: Literal["rag", "web", "hybrid"] = Field(
        description="Which source(s) should answer this query"
    )
    reasoning: str = Field(description="One sentence explaining the choice")

@observe(name="router")
def router_node(state: AgentState) -> dict:
    messages = [
        SystemMessage(content=ROUTER_SYSTEM_PROMPT),
        SystemMessage(content=f"User question: {state['query']}"),
    ]
    decision = invoke_structured_with_fallback(messages, RouteDecision)
    logger.info("Route decision: %s (%s)", decision.route, decision.reasoning)
    return {"route": decision.route, "route_reasoning": decision.reasoning}


def route_selector(state: AgentState) -> list[str]:
    """Conditional-edge function: fans out to one or both retrieval nodes."""
    route = state["route"]
    if route == "rag":
        return ["retrieve_documents"]
    if route == "web":
        return ["search_web"]
    return ["retrieve_documents", "search_web"]