"""
Centralized, typed application settings.

Every configurable value lives here, sourced from environment variables
(via .env in local/dev, real env vars in prod). No module should read
os.environ directly — import `settings` from here instead. This keeps
config auditable and makes it trivial to override per-environment.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # App
    app_name: str = "agentic-rag"
    environment: str = "development"
    log_level: str = "INFO"

    # Postgres
    postgres_user: str = "agentic_rag"
    postgres_password: str = "change_me"
    postgres_db: str = "agentic_rag"
    postgres_host: str = "postgres"
    postgres_port: int = 5432

    # Redis
    redis_host: str = "redis"
    redis_port: int = 6379

    # Qdrant
    qdrant_host: str = "qdrant"
    qdrant_port: int = 6333
    qdrant_collection: str = "documents"

    # Embeddings
    embedding_provider: str = "local"  # "local" | "openai"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    # Chunking
    chunk_size_tokens: int = 600
    chunk_overlap_tokens: int = 80

    # Uploads
    max_upload_mb: int = 25
    upload_dir: str = "/data/uploads"

    # LLM: Groq is primary,
    # out or times out (rate limit, outage, etc). Both are configured —
    # missing keys just mean that provider can't be used.
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"

    # Fallback provider: OpenRouter, not Gemini — OpenRouter's free-tier
    # models (":free" suffix) require zero billing info, unlike Gemini's
    # free tier which turned out to need a linked billing account even
    # for $0 usage. OpenRouter is OpenAI-API-compatible, so it's used
    # via ChatOpenAI with a custom base_url rather than a dedicated SDK.
    openrouter_api_key: str = ""
    openrouter_model: str = "meta-llama/llama-3.1-8b-instruct:free"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    llm_temperature: float = 0.1
    llm_timeout_seconds: int = 30

    # Web search fallback/complement
    tavily_api_key: str = ""
    web_search_max_results: int = 5

    # Sparse embeddings (BM25-style, for hybrid search alongside dense)
    sparse_embedding_model: str = "Qdrant/bm25"

    # Reranking
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Retrieval
    retrieval_fetch_k: int = 20  # hybrid search candidates before rerank
    retrieval_top_k: int = 5  # chunks sent to the LLM after rerank

    # Short-term memory (Redis) — recent conversation turns
    redis_history_ttl_seconds: int = 3600
    redis_history_max_turns: int = 10

    # Long-term memory (Mem0 + Qdrant) — durable facts across sessions
    mem0_api_key: str = ""
    long_term_memory_collection: str = "long_term_memory"
    default_user_id: str = "default_user"

    # Observability (Phase 4) — Langfuse Cloud free tier by default.
    # Empty keys mean tracing is simply skipped (Langfuse's SDK no-ops
    # cleanly without credentials), so the app runs fine without it.
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def redis_url(self) -> str:
        return f"redis://{self.redis_host}:{self.redis_port}/0"


@lru_cache
def get_settings() -> Settings:
    """Settings are cached — env is read once per process, not per call."""
    return Settings()


settings = get_settings()
