"""PDF -> plain text extraction, one record per page.

Kept isolated behind a small dataclass so swapping the parsing backend
(e.g. to `unstructured` for scanned/complex PDFs in a later phase) only
touches this file.
"""

from dataclasses import dataclass

from pypdf import PdfReader

from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class PageText:
    page_number: int  # 1-indexed
    text: str


class PDFParseError(Exception):
    pass


def parse_pdf(file_path: str) -> list[PageText]:
    """Extract text page-by-page. Raises PDFParseError on unreadable files."""
    try:
        reader = PdfReader(file_path)
    except Exception as exc:  # noqa: BLE001 - surface as domain error
        raise PDFParseError(f"Could not open PDF at {file_path}: {exc}") from exc

    pages: list[PageText] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to extract text from page %d: %s", i, exc)
            text = ""
        pages.append(PageText(page_number=i, text=text.strip()))

    if not any(p.text for p in pages):
        raise PDFParseError(
            f"No extractable text found in {file_path} "
            "(likely a scanned/image-only PDF — OCR not yet supported)"
        )

    return pages
