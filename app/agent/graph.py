r"""
Agent graph:

    load_memory --> contextualize_query --> router --(rag)----------> retrieve_documents --\
                                                    --(web)----------> search_web -----------> synthesize --> save_memory --> END
                                                    --(hybrid)-------> retrieve_documents --/
                                                                     \-> search_web -------/

`route_selector` fans out to one or both retrieval nodes; LangGraph runs
whichever nodes are selected and only proceeds to `synthesize` once all
of them have completed for that step (join-on-completion is automatic
for parallel branches feeding a single downstream node).

`load_memory` runs first so router/contextualize/synthesis all have
recent conversation history + long-term facts available.
`contextualize_query` rewrites a follow-up like "what about the second
one?" into a standalone query BEFORE retrieval runs. `save_memory` runs
last so it persists the finished answer, not a partial one.
"""

from functools import lru_cache

from langfuse.decorators import langfuse_context, observe
from langgraph.graph import END, StateGraph

from app.agent.memory_nodes import load_memory_node, save_memory_node
from app.agent.query_rewrite import contextualize_query_node
from app.agent.retrieval_node import retrieve_documents_node
from app.agent.router import route_selector, router_node
from app.agent.state import AgentState
from app.agent.synthesis import synthesize_node
from app.agent.web_search_node import search_web_node


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("load_memory", load_memory_node)
    graph.add_node("contextualize_query", contextualize_query_node)
    graph.add_node("router", router_node)
    graph.add_node("retrieve_documents", retrieve_documents_node)
    graph.add_node("search_web", search_web_node)
    graph.add_node("synthesize", synthesize_node)
    graph.add_node("save_memory", save_memory_node)

    graph.set_entry_point("load_memory")
    graph.add_edge("load_memory", "contextualize_query")
    graph.add_edge("contextualize_query", "router")
    graph.add_conditional_edges(
        "router",
        route_selector,
        ["retrieve_documents", "search_web"],
    )
    graph.add_edge("retrieve_documents", "synthesize")
    graph.add_edge("search_web", "synthesize")
    graph.add_edge("synthesize", "save_memory")
    graph.add_edge("save_memory", END)

    return graph.compile()


@lru_cache
def get_agent_graph():
    """Compiled once per process — graph construction is pure wiring,
    no need to redo it per request."""
    return build_graph()


@observe(name="agent_run")
def run_agent(
    query: str,
    document_ids: list[str] | None = None,
    session_id: str | None = None,
    user_id: str | None = None,
) -> AgentState:
    # This is the trace ROOT: every @observe()-decorated node called
    # inside graph.invoke() nests under this span automatically, since
    # Langfuse tracks nesting via Python's call stack (contextvars), not
    # via LangGraph's own state — no config-threading through the graph
    # needed. session_id/user_id here are what let you filter "show me
    # this conversation" or "show me this user's history" in the
    # Langfuse UI directly.
    langfuse_context.update_current_trace(
        session_id=session_id, user_id=user_id, input={"query": query}
    )

    graph = get_agent_graph()
    initial_state: AgentState = {
        "query": query,
        "document_ids": document_ids,
        "session_id": session_id,
        "user_id": user_id,
    }
    result = graph.invoke(initial_state)

    # Route isn't known until after the router node runs, so the trace's
    # tags/output are filled in after the fact — this is what makes
    # "show me every hybrid-routed trace" filterable in the Langfuse UI
    # without opening each trace individually.
    langfuse_context.update_current_trace(
        tags=[result.get("route", "unknown")],
        output={"answer": result.get("answer", "")},
    )
    return result