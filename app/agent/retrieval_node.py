"""Document retrieval node: hybrid search -> rerank."""

from app.agent.state import AgentState
from app.core.logging import get_logger
from app.retrieval.hybrid_search import hybrid_search
from app.retrieval.reranker import rerank

logger = get_logger(__name__)


def retrieve_documents_node(state: AgentState) -> dict:
    candidates = hybrid_search(
        query=state["query"], document_ids=state.get("document_ids")
    )
    top_chunks = rerank(query=state["query"], chunks=candidates)
    logger.info("Retrieved %d chunks after rerank", len(top_chunks))
    return {"document_chunks": top_chunks}