# Agentic RAG — Production Build

A production-grade Agentic RAG system: real-time multi-PDF ingestion, hybrid
retrieval (Qdrant), agentic routing between document search and web search,
persistent memory, streaming responses, Langfuse observability, and a Ragas
eval gate in CI.

## Build Roadmap (5 Phases)

| Phase | Focus | Key Deliverables |
|---|---|---|
| **1 (this phase)** | Foundation & Ingestion | Repo scaffold, Docker Compose (Postgres/Redis/Qdrant), async PDF ingestion pipeline (parse → chunk → embed → upsert), Celery worker, ingestion status API |
| 2 | Retrieval & Agentic Orchestration | Hybrid search + reranker, LangGraph router (rag/web/hybrid), web search tool, synthesis node |
| 3 | Memory & Streaming | Redis short-term session memory, long-term memory (Mem0), SSE streaming answers |
| 4 | Observability & Eval | Langfuse tracing on every node, Ragas eval set + scoring, guardrails (prompt-injection check, groundedness check) |
| 5 | CI/CD & Hardening | GitHub Actions (lint, test, Ragas gate, build, push), production Dockerfiles, auth, rate limiting |

## Phase 1 — What's included

**Why this design:**
- PDF processing is CPU/IO heavy and can be slow for large files — it never
  runs inline on the request thread. Upload returns immediately with a
  `document_id`; a Celery worker does parse → chunk → embed → upsert, and
  status is polled/tracked in Postgres.
- Embedding provider is pluggable (`app/ingestion/embedder.py`) so you can
  swap local (sentence-transformers) for OpenAI/Cohere without touching the
  pipeline.
- Qdrant collection is created with **named vectors** so Phase 2 can add a
  sparse vector alongside the dense one for hybrid search without a schema
  migration.

### Run it

```bash
cp .env.example .env
docker compose up --build
```

- API docs: http://localhost:8000/docs
- Qdrant dashboard: http://localhost:6333/dashboard

### Try it

```bash
curl -X POST http://localhost:8000/api/v1/documents \
  -F "files=@/path/to/file1.pdf" \
  -F "files=@/path/to/file2.pdf"

curl http://localhost:8000/api/v1/documents/{document_id}/status
```

### Project layout

```
app/
  api/routes/ingestion.py   # upload + status endpoints
  core/logging.py           # structured logging setup
  db/models.py              # SQLAlchemy models (Document, Chunk status)
  db/postgres.py            # async engine/session
  ingestion/
    parser.py               # PDF -> raw text per page
    chunker.py               # text -> overlapping chunks
    embedder.py              # pluggable embedding provider
    qdrant_store.py          # Qdrant collection mgmt + upsert
    pipeline.py              # orchestrates parse->chunk->embed->upsert
  workers/
    celery_app.py            # Celery app + Redis broker config
    tasks.py                 # ingest_document task
  schemas/ingestion.py        # Pydantic request/response models
  main.py                     # FastAPI app factory
  config.py                   # Settings (pydantic-settings, env-driven)
tests/test_ingestion.py       # chunker + pipeline unit tests
```

Next: **Phase 2** adds the LangGraph agent that queries this Qdrant store,
decides when to fall back to web search, and reranks results.
