import pytest

from indexing import service
from ingestion.models import DocumentChunk


def _chunk(
    chunk_id: str = "chunk-1",
    text: str = "A research passage.",
    start_page: int = 1,
    end_page: int = 2,
    metadata: dict[str, str] | None = None,
) -> DocumentChunk:
    return DocumentChunk(
        document_id="document-1",
        chunk_id=chunk_id,
        text=text,
        start_page=start_page,
        end_page=end_page,
        metadata=metadata or {"source_type": "pdf"},
    )


def test_empty_input_is_rejected():
    with pytest.raises(ValueError, match="must not be empty"):
        service.index([])


@pytest.mark.parametrize(
    "chunk",
    [
        _chunk(text="   "),
        _chunk(start_page=0),
        _chunk(start_page=3, end_page=2),
    ],
)
def test_invalid_chunks_are_rejected(chunk):
    with pytest.raises(ValueError):
        service.index([chunk])


def test_successful_indexing_preserves_source_and_creates_one_embedding(monkeypatch):
    chunks = [_chunk(), _chunk(chunk_id="chunk-2", text="Another passage.")]
    calls: list[list[str]] = []

    def embed(texts):
        calls.append(texts)
        return [[0.1, 0.2], [0.3, 0.4]]

    monkeypatch.setattr(service, "_embed_texts", embed)

    result = service.index(chunks)

    assert calls == [["A research passage.", "Another passage."]]
    assert len(result) == 2
    assert result[0].document_id == chunks[0].document_id
    assert result[0].chunk_id == chunks[0].chunk_id
    assert result[0].text == chunks[0].text
    assert result[0].start_page == chunks[0].start_page
    assert result[0].end_page == chunks[0].end_page
    assert result[0].metadata == chunks[0].metadata
    assert result[0].embedding == [0.1, 0.2]


def test_inconsistent_embedding_dimensions_are_rejected(monkeypatch):
    monkeypatch.setattr(service, "_embed_texts", lambda texts: [[0.1], [0.2, 0.3]])

    with pytest.raises(RuntimeError, match="inconsistent dimensions"):
        service.index([_chunk(), _chunk(chunk_id="chunk-2")])


def test_embedding_failure_returns_no_partial_results(monkeypatch):
    def embed(texts):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(service, "_embed_texts", embed)

    with pytest.raises(RuntimeError, match="provider unavailable"):
        service.index([_chunk()])
