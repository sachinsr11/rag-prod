from types import SimpleNamespace

import pytest
from qdrant_client.models import Distance, VectorParams

from indexing.models import IndexedChunk
from storage import service

_EMBEDDING_SIZE = 1024


def _chunk(
    chunk_id: str = "chunk-1",
    text: str = "A research passage.",
    start_page: int = 1,
    end_page: int = 2,
    metadata: dict[str, str] | None = None,
    embedding: list[float] | None = None,
) -> IndexedChunk:
    return IndexedChunk(
        document_id="document-1",
        chunk_id=chunk_id,
        text=text,
        start_page=start_page,
        end_page=end_page,
        metadata=metadata or {"source_type": "pdf"},
        embedding=embedding if embedding is not None else [0.1] * _EMBEDDING_SIZE,
    )


def _vector() -> list[float]:
    return [0.1] * _EMBEDDING_SIZE


class FakeQdrantClient:
    def __init__(self):
        self.collections = set()
        self.create_calls = []
        self.points: dict[str, object] = {}
        self.query_calls = []
        self.upsert_error = None
        self.query_error = None

    def collection_exists(self, collection_name):
        return collection_name in self.collections

    def create_collection(self, collection_name, vectors_config):
        self.collections.add(collection_name)
        self.create_calls.append((collection_name, vectors_config))

    def upsert(self, collection_name, points):
        if self.upsert_error:
            raise self.upsert_error
        for point in points:
            self.points[point.id] = point

    def query_points(self, collection_name, query, limit, with_payload, with_vectors):
        if self.query_error:
            raise self.query_error
        self.query_calls.append((collection_name, query, limit, with_payload, with_vectors))
        stored = list(self.points.values())
        return SimpleNamespace(
            points=[
                SimpleNamespace(
                    id=point.id,
                    score=0.9,
                    payload=point.payload,
                    vector=point.vector,
                )
                for point in stored[:limit]
            ]
        )


@pytest.fixture
def client(monkeypatch):
    fake = FakeQdrantClient()
    monkeypatch.setattr(service, "_client", lambda: fake)
    return fake


def test_add_ensures_collection_and_stores_chunks(client):
    chunks = [_chunk(), _chunk(chunk_id="chunk-2", text="Another passage.")]

    service.store(chunks)

    assert "research_papers" in client.collections
    collection, vectors_config = client.create_calls[0]
    assert collection == "research_papers"
    assert isinstance(vectors_config, VectorParams)
    assert vectors_config.size == _EMBEDDING_SIZE
    assert vectors_config.distance == Distance.COSINE

    stored = client.points
    assert set(stored) == {"chunk-1", "chunk-2"}
    assert stored["chunk-1"].vector == chunks[0].embedding
    assert stored["chunk-1"].payload == {
        "document_id": "document-1",
        "chunk_id": "chunk-1",
        "text": "A research passage.",
        "start_page": 1,
        "end_page": 2,
        "metadata": {"source_type": "pdf"},
    }


def test_add_upserts_by_stable_chunk_id(client):
    service.store([_chunk(text="First version.")])

    updated = _chunk(text="Second version.", embedding=[0.9] * _EMBEDDING_SIZE)
    service.store([updated])

    assert len(client.points) == 1
    assert client.points["chunk-1"].payload["text"] == "Second version."
    assert client.points["chunk-1"].vector == [0.9] * _EMBEDDING_SIZE


def test_add_does_not_recreate_existing_collection(client):
    client.collections.add("research_papers")

    service.store([_chunk()])

    assert client.create_calls == []


def test_search_returns_matching_chunks_with_default_top_k(client):
    service.store([_chunk(), _chunk(chunk_id="chunk-2"), _chunk(chunk_id="chunk-3")])

    results = service.search(_vector())

    collection, query, limit, with_payload, with_vectors = client.query_calls[0]
    assert collection == "research_papers"
    assert query == _vector()
    assert limit == 5
    assert with_payload is True
    assert with_vectors is True
    assert [result.chunk_id for result in results] == ["chunk-1", "chunk-2", "chunk-3"]


def test_search_respects_top_k(client):
    service.store([_chunk(), _chunk(chunk_id="chunk-2"), _chunk(chunk_id="chunk-3")])

    results = service.search(_vector(), top_k=2)

    assert client.query_calls[0][2] == 2
    assert len(results) == 2


def test_search_reconstructs_indexed_chunk_source_fields(client):
    chunk = _chunk()
    service.store([chunk])

    result = service.search(_vector())[0]

    assert isinstance(result, IndexedChunk)
    assert result.document_id == chunk.document_id
    assert result.chunk_id == chunk.chunk_id
    assert result.text == chunk.text
    assert result.start_page == chunk.start_page
    assert result.end_page == chunk.end_page
    assert result.metadata == chunk.metadata
    assert result.embedding == chunk.embedding


def test_add_rejects_empty_and_invalid_input():
    with pytest.raises(ValueError, match="must not be empty"):
        service.store([])

    with pytest.raises(TypeError, match="IndexedChunk"):
        service.store(["not a chunk"])

    with pytest.raises(ValueError, match="chunk_id"):
        service.store([_chunk(chunk_id="")])

    with pytest.raises(ValueError, match="text"):
        service.store([_chunk(text="   ")])

    with pytest.raises(ValueError, match="page range"):
        service.store([_chunk(start_page=0)])

    with pytest.raises(ValueError, match="size 1024"):
        service.store([_chunk(embedding=[0.1, 0.2])])


def test_search_rejects_invalid_input():
    with pytest.raises(ValueError, match="non-empty"):
        service.search([], top_k=5)

    with pytest.raises(ValueError, match="size 1024"):
        service.search([0.1, 0.2], top_k=5)

    with pytest.raises(TypeError, match="numbers"):
        service.search(["a"] * _EMBEDDING_SIZE, top_k=5)

    for top_k in [0, -1, True, 2.5, "5"]:
        with pytest.raises(ValueError, match="top_k"):
            service.search(_vector(), top_k=top_k)


def test_store_wraps_provider_errors_and_returns_no_partial_results(client):
    client.upsert_error = RuntimeError("connection lost")

    with pytest.raises(service.StorageError, match="store"):
        service.store([_chunk()])

    assert client.points == {}


def test_search_wraps_provider_errors(client):
    client.query_error = RuntimeError("connection lost")

    with pytest.raises(service.StorageError, match="search"):
        service.search(_vector(), top_k=5)


def test_client_requires_configuration(monkeypatch):
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.delenv("QDRANT_API_KEY", raising=False)

    with pytest.raises(service.StorageError, match="QDRANT_URL"):
        service._client()
