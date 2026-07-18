"""Celery app instance. Broker and result backend both point at Redis —
fine for Phase 1's single task type; revisit if task volume grows."""

from celery import Celery

from app.config import settings

celery_app = Celery(
    "agentic_rag",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=["app.workers.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_track_started=True,
    task_time_limit=60 * 10,  # 10 min hard limit per document
    task_acks_late=True,  # re-queue if a worker dies mid-task
    worker_prefetch_multiplier=1,  # don't hoard tasks — fairer across workers
)
