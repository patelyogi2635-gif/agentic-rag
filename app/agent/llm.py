"""
LLM access with automatic Groq -> OpenRouter fallback.

Groq is primary (fast, cheap, matches the existing ResearchMind stack).
OpenRouter is the fallback for when Groq errors, times out, or rate-limits —
different provider, different infra, so a Groq outage doesn't take the
whole agent down. Every call in the agent graph goes through
`invoke_with_fallback` rather than touching a provider client directly,
so the fallback logic lives in exactly one place.
"""

from functools import lru_cache
from typing import TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from app.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)


@lru_cache
def get_primary_llm() -> BaseChatModel:
    from langchain_groq import ChatGroq

    return ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_seconds,
    )


@lru_cache
def get_fallback_llm() -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.openrouter_model,
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_seconds,
    )


def invoke_with_fallback(messages: list[BaseMessage]) -> BaseMessage:
    """Plain chat completion, Groq first, OpenRouter on any exception."""
    try:
        return get_primary_llm().invoke(messages)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Groq call failed (%s) — falling back to OpenRouter", exc)
        return get_fallback_llm().invoke(messages)


def invoke_structured_with_fallback(messages: list[BaseMessage], schema: type[T]) -> T:
    """Structured-output chat completion (e.g. the router's route decision),
    Groq first, OpenRouter on any exception — including schema-validation
    failures, since a malformed structured response is as much a
    "this provider didn't work" signal as a network error."""
    try:
        structured_llm = get_primary_llm().with_structured_output(schema)
        return structured_llm.invoke(messages)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Groq structured call failed (%s) — falling back to OpenRouter", exc
        )
        structured_llm = get_fallback_llm().with_structured_output(schema)
        return structured_llm.invoke(messages)


def stream_with_fallback(messages: list[BaseMessage]):
    """Yields answer text chunks as they're generated.

    Fallback only covers the case where Groq fails before yielding
    anything (auth error, connection refused, rate limit on the first
    request) — once tokens have already been streamed to the caller,
    switching providers mid-stream isn't possible (the caller would end
    up with a duplicated/garbled answer), so a failure after the first
    chunk just ends the stream and logs it.

    `next(stream)` is deliberately isolated in its own try/except — the
    later `yield` statements sit outside any try block, so a consumer
    closing the generator early (e.g. client disconnect) can't be
    misread as a Groq failure and trigger a spurious OpenRouter fallback.
    """
    try:
        stream = get_primary_llm().stream(messages)
        first_chunk = next(stream)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Groq streaming failed before first chunk (%s) — falling back to OpenRouter", exc
        )
        for chunk in get_fallback_llm().stream(messages):
            if chunk.content:
                yield chunk.content
        return

    if first_chunk.content:
        yield first_chunk.content

    try:
        for chunk in stream:
            if chunk.content:
                yield chunk.content
    except Exception as exc:  # noqa: BLE001
        logger.error("Groq streaming failed mid-stream (%s) — stream ends here", exc)