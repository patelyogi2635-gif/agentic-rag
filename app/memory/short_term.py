"""
Short-term memory: per-session conversation history in Redis.

Kept separate from long-term memory (Mem0/Qdrant) on purpose — this is
raw recent turns for immediate conversational continuity ("what about
the second one?"), with a short TTL and a hard cap on turn count. Long-
term memory is for durable facts that should survive across sessions.

Sync client (not redis.asyncio) to match the rest of the codebase's
pattern: blocking calls wrapped in asyncio.to_thread at the API layer,
same as the embedder and LLM calls.
"""

import json
from functools import lru_cache

from redis import Redis

from app.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


@lru_cache
def get_redis_client() -> Redis:
    return Redis(host=settings.redis_host, port=settings.redis_port, decode_responses=True)


def _key(session_id: str) -> str:
    return f"chat_history:{session_id}"


def get_history(session_id: str) -> list[dict]:
    """Returns recent turns oldest-first: [{"role": "user"|"assistant", "content": str}, ...]"""
    client = get_redis_client()
    raw = client.get(_key(session_id))
    if not raw:
        return []
    return json.loads(raw)


def append_turn(session_id: str, role: str, content: str) -> None:
    """Appends one message and trims to the last N turns. Resets the TTL
    on every write so an active conversation doesn't expire mid-use."""
    history = get_history(session_id)
    history.append({"role": role, "content": content})
    history = history[-settings.redis_history_max_turns :]

    client = get_redis_client()
    client.set(
        _key(session_id),
        json.dumps(history),
        ex=settings.redis_history_ttl_seconds,
    )
    logger.info("Session %s: history now %d turns", session_id, len(history))


def clear_history(session_id: str) -> None:
    get_redis_client().delete(_key(session_id))