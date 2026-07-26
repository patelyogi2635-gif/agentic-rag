"""
Memory nodes: load context in before routing/retrieval, save the new
turn out after synthesis.

Kept as separate nodes (not folded into router/synthesis) so each has
one job — router still only routes, synthesis still only synthesizes —
and so memory can be swapped or disabled without touching either.
"""

from langfuse.decorators import observe

from app.agent.state import AgentState
from app.core.logging import get_logger
from app.memory.long_term import add_memory, search_memory
from app.memory.short_term import append_turn, get_history

logger = get_logger(__name__)


@observe(name="load_memory")
def load_memory_node(state: AgentState) -> dict:
    session_id = state.get("session_id")
    user_id = state.get("user_id")

    chat_history = get_history(session_id) if session_id else []
    memory_facts = search_memory(user_id, state["query"]) if user_id else []

    logger.info(
        "Loaded memory: %d recent turns, %d long-term facts",
        len(chat_history),
        len(memory_facts),
    )
    return {"chat_history": chat_history, "memory_facts": memory_facts}


@observe(name="save_memory")
def save_memory_node(state: AgentState) -> dict:
    session_id = state.get("session_id")
    user_id = state.get("user_id")
    answer = state.get("answer", "")

    if session_id:
        append_turn(session_id, "user", state["query"])
        append_turn(session_id, "assistant", answer)

    if user_id and answer:
        add_memory(user_id, state["query"], answer)

    return {"memory_saved": True}