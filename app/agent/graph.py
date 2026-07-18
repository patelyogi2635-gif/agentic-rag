r"""
Agent graph:

    router --(rag)----------> retrieve_documents --> synthesize
           --(web)----------> search_web ----------> synthesize
           --(hybrid)-------> retrieve_documents --> synthesize
                            \-> search_web -------/

`route_selector` fans out to one or both retrieval nodes; LangGraph runs
whichever nodes are selected and only proceeds to `synthesize` once all
of them have completed for that step (join-on-completion is automatic
for parallel branches feeding a single downstream node).
"""

from functools import lru_cache

from langgraph.graph import END, StateGraph

from app.agent.retrieval_node import retrieve_documents_node
from app.agent.router import route_selector, router_node
from app.agent.state import AgentState
from app.agent.synthesis import synthesize_node
from app.agent.web_search_node import search_web_node


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("router", router_node)
    graph.add_node("retrieve_documents", retrieve_documents_node)
    graph.add_node("search_web", search_web_node)
    graph.add_node("synthesize", synthesize_node)

    graph.set_entry_point("router")
    graph.add_conditional_edges(
        "router",
        route_selector,
        ["retrieve_documents", "search_web"],
    )
    graph.add_edge("retrieve_documents", "synthesize")
    graph.add_edge("search_web", "synthesize")
    graph.add_edge("synthesize", END)

    return graph.compile()


@lru_cache
def get_agent_graph():
    """Compiled once per process — graph construction is pure wiring,
    no need to redo it per request."""
    return build_graph()


def run_agent(query: str, document_ids: list[str] | None = None) -> AgentState:
    graph = get_agent_graph()
    initial_state: AgentState = {"query": query, "document_ids": document_ids}
    return graph.invoke(initial_state)