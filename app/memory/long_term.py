"""
Long-term memory: durable facts that persist across sessions, via Mem0.

Configured to reuse infrastructure you already have running rather than
adding new dependencies:
- Vector store: your existing Qdrant instance, in a separate
  "long_term_memory" collection (kept apart from "documents" — different
  data, different lifecycle, no reason to share a collection).
- LLM: Groq (fact extraction from conversation turns) — same provider
  as the rest of the agent, no second API key needed.
- Embedder: the same local BAAI/bge-small-en-v1.5 model used for
  document ingestion, for consistency (though Mem0 loads its own
  instance of it, separate from app.ingestion.embedder's cache).

Mem0's Memory (sync) client is used rather than AsyncMemory to match the
rest of the codebase's pattern — blocking calls wrapped in
asyncio.to_thread at the API layer.
"""

from functools import lru_cache

from app.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


@lru_cache
def get_long_term_memory():
    from mem0 import Memory
    from mem0.configs.base import MemoryConfig
    from mem0.embeddings.configs import EmbedderConfig
    from mem0.llms.configs import LlmConfig
    from mem0.vector_stores.configs import VectorStoreConfig

    config = MemoryConfig(
        vector_store=VectorStoreConfig(
            provider="qdrant",
            config={
                "collection_name": settings.long_term_memory_collection,
                "embedding_model_dims": settings.embedding_dim,
                "host": settings.qdrant_host,
                "port": settings.qdrant_port,
            },
        ),
        llm=LlmConfig(
            provider="groq",
            config={"model": settings.groq_model, "api_key": settings.groq_api_key},
        ),
        embedder=EmbedderConfig(
            provider="huggingface",
            config={"model": settings.embedding_model, "embedding_dims": settings.embedding_dim},
        ),
    )
    logger.info(
        "Initializing long-term memory (collection=%s)", settings.long_term_memory_collection
    )
    return Memory(config=config)


def add_memory(user_id: str, query: str, answer: str) -> None:
    """Lets Mem0's own LLM-based extraction decide what's worth keeping
    long-term from this turn (preferences, recurring facts, etc.) rather
    than storing every raw turn — that's short-term memory's job."""
    memory = get_long_term_memory()
    try:
        memory.add(
            messages=[
                {"role": "user", "content": query},
                {"role": "assistant", "content": answer},
            ],
            user_id=user_id,
        )
    except Exception as exc:  # noqa: BLE001
        # Long-term memory is an enhancement, not a dependency the request
        # should fail on — log and move on.
        logger.warning("Failed to write long-term memory for %s: %s", user_id, exc)


def search_memory(user_id: str, query: str, top_k: int = 5) -> list[str]:
    memory = get_long_term_memory()
    try:
        # mem0ai's search() dropped the direct user_id kwarg in favor of
        # a filters dict — passing user_id= directly raises "Top-level
        # entity parameters ... are not supported in search()".
        result = memory.search(query=query, filters={"user_id": user_id}, top_k=top_k)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to search long-term memory for %s: %s", user_id, exc)
        return []

    entries = result.get("results", result) if isinstance(result, dict) else result
    return [entry["memory"] for entry in entries if "memory" in entry]