"""Web search node, backed by Tavily."""

from functools import lru_cache

from app.agent.state import AgentState, WebResult
from app.config import settings
from app.core.logging import get_logger
from langfuse.decorators import observe

logger = get_logger(__name__)


@lru_cache
def _get_tavily_client():
    from tavily import TavilyClient

    return TavilyClient(api_key=settings.tavily_api_key)


@observe(name="search_web")
def search_web_node(state: AgentState) -> dict:
    search_query = state.get("search_query") or state["query"]
    client = _get_tavily_client()
    try:
        response = client.search(
            query=search_query,
            max_results=settings.web_search_max_results,
            search_depth="basic",
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("Web search failed: %s", exc)
        return {"web_results": []}

    results: list[WebResult] = [
        WebResult(
            title=item.get("title", ""),
            url=item.get("url", ""),
            content=item.get("content", ""),
        )
        for item in response.get("results", [])
    ]
    logger.info("Web search returned %d results", len(results))
    return {"web_results": results}