"""
Langfuse tracing configuration.

Called once at process startup (FastAPI lifespan) so every @observe()
decorated function downstream picks up the same client config. Tracing
is a clean no-op with empty keys — configure() with no credentials just
means the SDK has nothing to send anywhere, nothing else breaks.
"""

from langfuse.decorators import langfuse_context

from app.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_configured = False


def configure_langfuse() -> None:
    global _configured
    if _configured:
        return

    langfuse_context.configure(
        public_key=settings.langfuse_public_key or None,
        secret_key=settings.langfuse_secret_key or None,
        host=settings.langfuse_host,
    )
    _configured = True

    if settings.langfuse_public_key:
        logger.info("Langfuse tracing configured (host=%s)", settings.langfuse_host)
    else:
        logger.info("Langfuse tracing disabled (no LANGFUSE_PUBLIC_KEY set)")