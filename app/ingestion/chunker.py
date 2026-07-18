"""Token-aware chunking with overlap.

Uses whitespace tokenization as a fast, dependency-free proxy for token
count. It's an approximation (not a real tokenizer), which is fine for
chunk sizing — swap in `tiktoken` here if you need exact counts for a
specific model's context budget.
"""

from dataclasses import dataclass

from app.config import settings
from app.ingestion.parser import PageText


@dataclass(frozen=True)
class Chunk:
    text: str
    chunk_index: int
    page_start: int
    page_end: int


def _word_count(text: str) -> int:
    return len(text.split())


def chunk_pages(
    pages: list[PageText],
    chunk_size_tokens: int | None = None,
    overlap_tokens: int | None = None,
) -> list[Chunk]:
    """Concatenate page text, then split into overlapping windows while
    tracking which source pages each chunk spans (needed for citations)."""
    chunk_size = chunk_size_tokens or settings.chunk_size_tokens
    overlap = overlap_tokens or settings.chunk_overlap_tokens
    if overlap >= chunk_size:
        raise ValueError("overlap_tokens must be smaller than chunk_size_tokens")

    # Flatten to a word list tagged with the page it came from.
    tagged_words: list[tuple[str, int]] = []
    for page in pages:
        for word in page.text.split():
            tagged_words.append((word, page.page_number))

    chunks: list[Chunk] = []
    step = chunk_size - overlap
    idx = 0
    chunk_index = 0

    while idx < len(tagged_words):
        window = tagged_words[idx : idx + chunk_size]
        if not window:
            break
        words = [w for w, _ in window]
        pages_in_window = [p for _, p in window]
        chunks.append(
            Chunk(
                text=" ".join(words),
                chunk_index=chunk_index,
                page_start=min(pages_in_window),
                page_end=max(pages_in_window),
            )
        )
        chunk_index += 1
        idx += step

    return chunks
