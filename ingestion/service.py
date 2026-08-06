import hashlib
import re
from collections.abc import Iterable

from .models import DocumentChunk, IngestionResult
from .pdf_reader import read_pages


_MAX_WORDS_PER_CHUNK = 1200


def ingest(pdf_bytes: bytes) -> IngestionResult:
    """Convert PDF bytes into normalized, page-aware document chunks."""
    if not isinstance(pdf_bytes, bytes):
        raise TypeError("pdf_bytes must be bytes")

    document_id = hashlib.sha256(pdf_bytes).hexdigest()
    pages = read_pages(pdf_bytes)
    page_count = len(pages)

    if page_count == 0:
        raise ValueError("PDF contains no pages")

    normalized_pages = [_normalize_text(page) for page in pages]
    chunks = _build_chunks(document_id, normalized_pages)

    if not chunks:
        raise ValueError("PDF contains no extractable text")

    result = IngestionResult(
        document_id=document_id,
        filename="document.pdf",
        page_count=page_count,
        chunks=chunks,
    )
    _validate_result(result)
    return result


def _normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    paragraphs = re.split(r"\n\s*\n", text)
    paragraphs = [re.sub(r"\s+", " ", paragraph).strip() for paragraph in paragraphs]
    return "\n\n".join(paragraph for paragraph in paragraphs if paragraph)


def _build_chunks(document_id: str, pages: list[str]) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    current_parts: list[str] = []
    current_word_count = 0
    current_start_page: int | None = None
    current_end_page: int | None = None

    def flush() -> None:
        nonlocal current_parts, current_word_count, current_start_page, current_end_page
        if not current_parts:
            return
        chunk_number = len(chunks)
        chunks.append(
            DocumentChunk(
                document_id=document_id,
                chunk_id=f"{document_id}:{chunk_number}",
                text="\n\n".join(current_parts),
                start_page=current_start_page or 0,
                end_page=current_end_page or 0,
                metadata={"source_type": "pdf"},
            )
        )
        current_parts = []
        current_word_count = 0
        current_start_page = None
        current_end_page = None

    for page_number, page_text in enumerate(pages, start=1):
        for paragraph in _paragraphs(page_text):
            words = paragraph.split()
            if not words:
                continue

            if current_parts and current_word_count + len(words) > _MAX_WORDS_PER_CHUNK:
                flush()

            if current_start_page is None:
                current_start_page = page_number
            current_end_page = page_number

            if len(words) <= _MAX_WORDS_PER_CHUNK:
                current_parts.append(paragraph)
                current_word_count += len(words)
                continue

            for word_start in range(0, len(words), _MAX_WORDS_PER_CHUNK):
                if current_parts:
                    flush()
                part = " ".join(words[word_start : word_start + _MAX_WORDS_PER_CHUNK])
                current_parts.append(part)
                current_word_count = len(part.split())
                current_start_page = page_number
                current_end_page = page_number
                flush()

    flush()
    return chunks


def _paragraphs(text: str) -> Iterable[str]:
    return (paragraph for paragraph in text.split("\n\n") if paragraph.strip())


def _validate_result(result: IngestionResult) -> None:
    if not result.document_id or not result.filename or result.page_count < 1:
        raise ValueError("Invalid ingestion result")
    if not result.chunks:
        raise ValueError("Ingestion result contains no chunks")

    chunk_ids: set[str] = set()
    for chunk in result.chunks:
        if chunk.document_id != result.document_id:
            raise ValueError("Chunk document_id does not match result")
        if chunk.chunk_id in chunk_ids:
            raise ValueError("Chunk IDs must be unique")
        if not chunk.text.strip():
            raise ValueError("Chunks must contain text")
        if not 1 <= chunk.start_page <= chunk.end_page <= result.page_count:
            raise ValueError("Chunk page range is invalid")
        chunk_ids.add(chunk.chunk_id)
