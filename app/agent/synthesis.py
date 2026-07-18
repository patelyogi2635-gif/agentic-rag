"""
Synthesis node: the only node that calls the LLM for the final answer.

Builds a context block from whichever sources actually ran (rag-only
state has no web_results, web-only has no document_chunks, hybrid has
both), and instructs the model to attribute each claim to its source
so the user can tell what came from their PDF vs. the web.
"""

from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.llm import invoke_with_fallback
from app.agent.state import AgentState
from app.core.logging import get_logger

logger = get_logger(__name__)

SYNTHESIS_SYSTEM_PROMPT = """You answer the user's question using ONLY the \
context provided below. Do not use outside knowledge beyond what's given.

When you use a document chunk, cite it like [Doc: filename, p.X].
When you use a web result, cite it like [Web: title].
If the context doesn't contain enough to answer, say so plainly instead \
of guessing.

Be direct and concise. Do not restate the question."""


def _format_document_context(state: AgentState) -> str:
    chunks = state.get("document_chunks") or []
    if not chunks:
        return ""
    parts = []
    for chunk in chunks:
        page_ref = (
            f"p.{chunk.page_start}"
            if chunk.page_start == chunk.page_end
            else f"pp.{chunk.page_start}-{chunk.page_end}"
        )
        parts.append(f"[Doc: {chunk.filename}, {page_ref}]\n{chunk.text}")
    return "\n\n".join(parts)


def _format_web_context(state: AgentState) -> str:
    results = state.get("web_results") or []
    if not results:
        return ""
    parts = [f"[Web: {r['title']}]\n{r['content']}" for r in results]
    return "\n\n".join(parts)


def synthesize_node(state: AgentState) -> dict:
    doc_context = _format_document_context(state)
    web_context = _format_web_context(state)

    context_sections = []
    if doc_context:
        context_sections.append(f"--- Document context ---\n{doc_context}")
    if web_context:
        context_sections.append(f"--- Web context ---\n{web_context}")

    if not context_sections:
        return {
            "answer": "I couldn't find any relevant information to answer that."
        }

    full_context = "\n\n".join(context_sections)
    messages = [
        SystemMessage(content=SYNTHESIS_SYSTEM_PROMPT),
        HumanMessage(
            content=f"Context:\n{full_context}\n\nQuestion: {state['query']}"
        ),
    ]

    response = invoke_with_fallback(messages)
    answer = response.content if hasattr(response, "content") else str(response)
    logger.info("Synthesized answer (%d chars)", len(answer))
    return {"answer": answer}