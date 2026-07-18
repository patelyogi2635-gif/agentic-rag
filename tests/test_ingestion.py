import pytest

from app.ingestion.chunker import chunk_pages
from app.ingestion.parser import PageText


def make_pages(word_count: int, words_per_page: int = 50) -> list[PageText]:
    words = [f"word{i}" for i in range(word_count)]
    pages = []
    page_num = 1
    for i in range(0, len(words), words_per_page):
        pages.append(PageText(page_number=page_num, text=" ".join(words[i : i + words_per_page])))
        page_num += 1
    return pages


def test_chunk_pages_respects_size_and_overlap():
    pages = make_pages(word_count=500)
    chunks = chunk_pages(pages, chunk_size_tokens=100, overlap_tokens=20)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.text.split()) <= 100
        assert chunk.page_start <= chunk.page_end


def test_chunk_pages_overlap_creates_shared_words():
    pages = make_pages(word_count=300)
    chunks = chunk_pages(pages, chunk_size_tokens=100, overlap_tokens=20)

    first_words = chunks[0].text.split()
    second_words = chunks[1].text.split()
    overlap = set(first_words[-20:]) & set(second_words[:20])
    assert len(overlap) > 0


def test_chunk_pages_rejects_invalid_overlap():
    pages = make_pages(word_count=100)
    with pytest.raises(ValueError):
        chunk_pages(pages, chunk_size_tokens=50, overlap_tokens=50)


def test_chunk_pages_empty_input_returns_no_chunks():
    assert chunk_pages([]) == []


def test_chunk_indices_are_sequential():
    pages = make_pages(word_count=400)
    chunks = chunk_pages(pages, chunk_size_tokens=100, overlap_tokens=10)
    indices = [c.chunk_index for c in chunks]
    assert indices == list(range(len(chunks)))
