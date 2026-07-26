"""Document retrieval node: hybrid search -> rerank."""

from langfuse.decorators import observe

from app.agent.state import AgentState
from app.core.logging import get_logger
from app.retrieval.hybrid_search import hybrid_search
from app.retrieval.reranker import rerank

logger = get_logger(__name__)


@observe(name="retrieve_documents")
def retrieve_documents_node(state: AgentState) -> dict:
    search_query = state.get("search_query") or state["query"]
    candidates = hybrid_search(
        query=search_query, document_ids=state.get("document_ids")
    )
    top_chunks = rerank(query=search_query, chunks=candidates)
    logger.info("Retrieved %d chunks after rerank", len(top_chunks))
    return {"document_chunks": top_chunks}