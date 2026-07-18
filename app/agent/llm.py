"""
LLM access with automatic Groq -> Gemini fallback.

Groq is primary (fast, cheap, matches the existing ResearchMind stack).
Gemini is the fallback for when Groq errors, times out, or rate-limits —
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
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.gemini_api_key,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_seconds,
    )


def invoke_with_fallback(messages: list[BaseMessage]) -> BaseMessage:
    """Plain chat completion, Groq first, Gemini on any exception."""
    try:
        return get_primary_llm().invoke(messages)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Groq call failed (%s) — falling back to Gemini", exc)
        return get_fallback_llm().invoke(messages)


def invoke_structured_with_fallback(messages: list[BaseMessage], schema: type[T]) -> T:
    """Structured-output chat completion (e.g. the router's route decision),
    Groq first, Gemini on any exception — including schema-validation
    failures, since a malformed structured response is as much a
    "this provider didn't work" signal as a network error."""
    try:
        structured_llm = get_primary_llm().with_structured_output(schema)
        return structured_llm.invoke(messages)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Groq structured call failed (%s) — falling back to Gemini", exc
        )
        structured_llm = get_fallback_llm().with_structured_output(schema)
        return structured_llm.invoke(messages)