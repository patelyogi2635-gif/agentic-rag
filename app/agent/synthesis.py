"""
Synthesis node: the only node that calls the LLM for the final answer.

Builds a context block from whichever sources actually ran (rag-only
state has no web_results, web-only has no document_chunks, hybrid has
both), and instructs the model to attribute each claim to its source
so the user can tell what came from their PDF vs. the web.

Also folds in short-term chat history (for pronoun/follow-up
resolution — "what about the second one?") and long-term memory facts
(durable preferences/context from past sessions), when present.

The "this already happened" marker is folded into the first history
message's own text rather than added as a separate SystemMessage.
Gemini's LangChain integration only accepts a SystemMessage as the very
first message in the list — a second one anywhere else raises
"Unexpected message with type SystemMessage" — so this keeps exactly
one system message total, compatible with both Groq and the Gemini
fallback.

`build_synthesis_messages` is shared with the streaming endpoint so both
paths construct the exact same prompt.
"""

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.agent.llm import invoke_with_fallback
from app.agent.state import AgentState
from app.core.logging import get_logger
from langfuse.decorators import observe

logger = get_logger(__name__)

SYNTHESIS_SYSTEM_PROMPT = """You answer the user's question using ONLY the \
context provided below for FACTS. Do not use outside knowledge beyond what's given.

When you use a document chunk, cite it like [Doc: filename, p.X].
When you use a web result, cite it like [Web: title].
If the context doesn't contain enough to answer, say so plainly instead \
of guessing.

If a "[Recent conversation below already happened]" marker appears below, \
this is a REAL, ONGOING conversation — those turns already happened. Never \
say the conversation "just started" or that you have "no prior information" \
if that marker is present. Use it to resolve references like "that", "the \
second one", or "what about X" to a specific thing the user already asked \
about, then answer that resolved question using the document/web context \
for facts.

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


def build_synthesis_messages(state: AgentState) -> list[BaseMessage] | None:
    """Returns None if there's no context to answer from — caller decides
    what to do (non-streaming returns a canned message, streaming yields
    it as a single SSE chunk)."""
    doc_context = _format_document_context(state)
    web_context = _format_web_context(state)

    context_sections = []
    if doc_context:
        context_sections.append(f"--- Document context ---\n{doc_context}")
    if web_context:
        context_sections.append(f"--- Web context ---\n{web_context}")

    if not context_sections:
        return None

    memory_facts = state.get("memory_facts") or []
    system_content = SYNTHESIS_SYSTEM_PROMPT
    if memory_facts:
        facts_block = "\n".join(f"- {fact}" for fact in memory_facts)
        system_content += f"\n\nRemembered facts about this user:\n{facts_block}"

    messages: list[BaseMessage] = [SystemMessage(content=system_content)]

    # Gemini's LangChain integration only accepts a SystemMessage as the
    # very first message in the list — a second one anywhere else raises
    # "Unexpected message with type SystemMessage". So the "this already
    # happened" marker is folded into the first history turn's own text
    # instead of being a separate SystemMessage, keeping exactly one
    # system message total and staying compatible with both providers.
    history = state.get("chat_history") or []
    for i, turn in enumerate(history):
        content = turn["content"]
        if i == 0:
            content = "[Recent conversation below already happened]\n" + content
        if turn["role"] == "user":
            messages.append(HumanMessage(content=content))
        else:
            messages.append(AIMessage(content=content))

    full_context = "\n\n".join(context_sections)
    messages.append(
        HumanMessage(content=f"Context:\n{full_context}\n\nQuestion: {state['query']}")
    )
    return messages

@observe(name="synthesize")
def synthesize_node(state: AgentState) -> dict:
    messages = build_synthesis_messages(state)
    if messages is None:
        return {
            "answer": "I couldn't find any relevant information to answer that."
        }

    response = invoke_with_fallback(messages)
    answer = response.content if hasattr(response, "content") else str(response)
    logger.info("Synthesized answer (%d chars)", len(answer))
    return {"answer": answer}