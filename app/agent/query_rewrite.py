"""
Query contextualization: turns a follow-up question that only makes sense
with context ("what about the second one?") into a standalone question
usable for retrieval ("what about Pymetrics, the second system compared
to the AI interview system?").

Why this node exists: hybrid_search embeds only the current turn's raw
query text. "What about the second one?" carries almost no retrievable
semantic content on its own, so retrieval returns whatever's generically
similar to that phrase rather than the chunk that actually discusses the
referenced item. The LLM resolves the reference correctly once history is
in its synthesis prompt (verified independently) — but retrieval runs
BEFORE synthesis, using the raw un-contextualized query, so the right
document chunks never make it into context for the LLM to work with in
the first place. The model then (correctly, per its instructions) refuses
to answer from context it doesn't have, rather than hallucinating.

Only fires when chat_history is non-empty — a first-turn query is already
standalone, so this adds zero extra latency/cost for the common case.
"""

from langchain_core.messages import HumanMessage, SystemMessage
from langfuse.decorators import observe

from app.agent.llm import invoke_with_fallback
from app.agent.state import AgentState
from app.core.logging import get_logger

logger = get_logger(__name__)

CONTEXTUALIZE_PROMPT = """Given the recent conversation and a follow-up \
question, rewrite the follow-up into a standalone question that makes \
sense without the conversation history. Preserve the user's intent \
exactly — do not answer it, just rewrite it. If the follow-up is already \
standalone, return it unchanged. Return ONLY the rewritten question, \
nothing else, no preamble."""


@observe(name="contextualize_query")
def contextualize_query_node(state: AgentState) -> dict:
    history = state.get("chat_history") or []
    if not history:
        return {"search_query": state["query"]}

    history_text = "\n".join(
        f"{'User' if turn['role'] == 'user' else 'Assistant'}: {turn['content']}"
        for turn in history
    )
    messages = [
        SystemMessage(content=CONTEXTUALIZE_PROMPT),
        HumanMessage(
            content=f"Conversation:\n{history_text}\n\nFollow-up question: {state['query']}"
        ),
    ]

    try:
        response = invoke_with_fallback(messages)
        rewritten = response.content.strip() if hasattr(response, "content") else None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Query contextualization failed (%s) — using raw query", exc)
        rewritten = None

    search_query = rewritten or state["query"]
    logger.info("Contextualized query: %r -> %r", state["query"], search_query)
    return {"search_query": search_query}