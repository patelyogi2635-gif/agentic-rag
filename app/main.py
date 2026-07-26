"""FastAPI app factory. Kept thin: wiring only, no business logic."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes.chat import router as chat_router
from app.api.routes.ingestion import router as ingestion_router
from app.config import settings
from app.core.logging import configure_logging, get_logger
from app.core.observability import configure_langfuse
from app.db.postgres import init_models

configure_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting %s (%s)", settings.app_name, settings.environment)
    configure_langfuse()
    await init_models()
    yield
    from langfuse.decorators import langfuse_context

    langfuse_context.flush()
    logger.info("Shutting down %s", settings.app_name)


def create_app() -> FastAPI:
    app = FastAPI(
        title="Agentic RAG",
        description="Production-grade Agentic RAG",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(ingestion_router)
    app.include_router(chat_router)

    @app.get("/health", tags=["health"])
    async def health() -> dict:
        return {"status": "ok", "environment": settings.environment}

    return app


app = create_app()