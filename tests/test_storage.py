import json
import uuid

import pytest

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
    """In-memory stand-in for the Qdrant REST transport.

    Mimics the subset of the Qdrant HTTP API that storage.service uses,
    recording calls and returning JSON-shaped responses without a network.
    """

    def __init__(self):
        self.known_collections: list[str] = []
        self.create_calls = []
        self.points: dict[str, dict] = {}
        self.query_calls = []
        self.get_collections_error = None
        self.upsert_error = None
        self.query_error = None

    def request(self, method: str, path: str, body=None):
        route = path.split("?")[0]
        if method == "GET" and route == "/collections":
            return self._get_collections()
        if method == "PUT" and route == "/collections/research_papers":
            return self._create_collection(body)
        if method == "PUT" and route == "/collections/research_papers/points":
            return self._upsert(body)
        if method == "POST" and route == "/collections/research_papers/points/query":
            return self._query(body)
        raise AssertionError(f"unexpected request: {method} {path}")

    def _get_collections(self):
        if self.get_collections_error:
            raise self.get_collections_error
        return {
            "result": {
                "collections": [
                    {"name": name} for name in self.known_collections
                ]
            }
        }

    def _create_collection(self, body):
        self.known_collections.append("research_papers")
        self.create_calls.append(("research_papers", body["vectors"]))

    def _upsert(self, body):
        if self.upsert_error:
            raise self.upsert_error
        for point in body["points"]:
            self.points[point["id"]] = point

    def _query(self, body):
        if self.query_error:
            raise self.query_error
        self.query_calls.append(
            (
                "research_papers",
                body["query"],
                body["limit"],
                body["with_payload"],
                body["with_vector"],
            )
        )
        stored = list(self.points.values())
        return {
            "result": {
                "points": [
                    {
                        "id": point["id"],
                        "score": 0.9,
                        "payload": point["payload"],
                        "vector": point["vector"],
                    }
                    for point in stored[: body["limit"]]
                ]
            }
        }


@pytest.fixture
def client(monkeypatch):
    fake = FakeQdrantClient()
    monkeypatch.setattr(service, "_client", lambda: fake)
    return fake


def test_setup_collection_creates_missing_collection(client):
    service.setup_collection()

    assert len(client.create_calls) == 1
    collection, vectors_config = client.create_calls[0]
    assert collection == "research_papers"
    assert vectors_config == {"size": _EMBEDDING_SIZE, "distance": "Cosine"}


def test_setup_collection_skips_existing_collection(client):
    client.known_collections.append("research_papers")

    service.setup_collection()

    assert client.create_calls == []


def test_setup_collection_wraps_provider_errors(client):
    client.get_collections_error = RuntimeError("connection lost")

    with pytest.raises(service.StorageError, match="set up"):
        service.setup_collection()


def test_store_stores_chunks_without_managing_collections(client):
    chunks = [_chunk(), _chunk(chunk_id="chunk-2", text="Another passage.")]

    service.store(chunks)

    stored = client.points
    by_chunk_id = {point["payload"]["chunk_id"]: point for point in stored.values()}
    assert set(by_chunk_id) == {"chunk-1", "chunk-2"}
    assert by_chunk_id["chunk-1"]["vector"] == chunks[0].embedding
    assert by_chunk_id["chunk-1"]["payload"] == {
        "document_id": "document-1",
        "chunk_id": "chunk-1",
        "text": "A research passage.",
        "start_page": 1,
        "end_page": 2,
        "metadata": {"source_type": "pdf"},
    }
    assert client.create_calls == []


def test_store_upserts_by_stable_chunk_id(client):
    service.store([_chunk(text="First version.")])

    updated = _chunk(text="Second version.", embedding=[0.9] * _EMBEDDING_SIZE)
    service.store([updated])

    assert len(client.points) == 1
    point = next(iter(client.points.values()))
    assert point["payload"]["chunk_id"] == "chunk-1"
    assert point["payload"]["text"] == "Second version."
    assert point["vector"] == [0.9] * _EMBEDDING_SIZE


def test_store_derives_stable_point_ids_from_chunk_ids(client):
    service.store([_chunk()])
    first_id = next(iter(client.points))

    service.store([_chunk()])

    assert list(client.points) == [first_id]
    assert uuid.UUID(first_id).version == 5


def test_store_maps_different_chunk_ids_to_different_point_ids(client):
    service.store([_chunk(), _chunk(chunk_id="chunk-2")])

    assert len(client.points) == 2
    assert len(set(client.points)) == 2


def test_store_preserves_original_chunk_id_in_payload(client):
    service.store([_chunk(chunk_id="chunk-1")])

    point = next(iter(client.points.values()))
    assert point["payload"]["chunk_id"] == "chunk-1"


def test_store_uses_derived_uuid_as_point_id(client):
    service.store([_chunk(chunk_id="chunk-1")])

    expected = str(uuid.uuid5(uuid.NAMESPACE_URL, "chunk-1"))
    assert list(client.points) == [expected]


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


def test_store_rejects_empty_and_invalid_input():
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
    monkeypatch.setattr(service, "_client_instance", None)
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.delenv("QDRANT_API_KEY", raising=False)

    with pytest.raises(service.StorageError, match="QDRANT_URL"):
        service._client()


def test_client_is_created_once_and_reused(monkeypatch):
    created = []

    def fake_qdrant_http(url, api_key):
        created.append({"url": url, "api_key": api_key})
        return object()

    monkeypatch.setattr(service, "_client_instance", None)
    monkeypatch.setenv("QDRANT_URL", "https://example.qdrant.io:6333")
    monkeypatch.setenv("QDRANT_API_KEY", "test-key")
    monkeypatch.setattr(service, "_QdrantHttp", fake_qdrant_http)

    first = service._client()
    second = service._client()

    assert first is second
    assert len(created) == 1
    assert created[0] == {
        "url": "https://example.qdrant.io:6333",
        "api_key": "test-key",
    }


def test_http_request_builds_request_and_parses_json(monkeypatch):
    calls = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            return b'{"result": true}'

    def fake_urlopen(req, timeout=None):
        calls.append(req)
        return FakeResponse()

    monkeypatch.setattr(service.urllib_request, "urlopen", fake_urlopen)

    transport = service._QdrantHttp(
        url="https://example.qdrant.io:6333/", api_key="test-key"
    )
    result = transport.request("PUT", "/collections/c/points", body={"points": []})

    assert result == {"result": True}
    assert len(calls) == 1
    req = calls[0]
    assert req.get_method() == "PUT"
    assert req.full_url == "https://example.qdrant.io:6333/collections/c/points"
    assert req.get_header("Api-key") == "test-key"
    assert req.get_header("Content-type") == "application/json"
    assert json.loads(req.data) == {"points": []}


def test_http_request_retries_connection_reset(monkeypatch):
    attempts = {"count": 0}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            return b"{}"

    def fake_urlopen(req, timeout=None):
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise service.urllib_error.URLError(
                ConnectionResetError(10054, "connection reset")
            )
        return FakeResponse()

    monkeypatch.setattr(service.urllib_request, "urlopen", fake_urlopen)
    monkeypatch.setattr(service.time, "sleep", lambda seconds: None)

    transport = service._QdrantHttp(url="https://example.qdrant.io:6333", api_key="key")
    result = transport.request("GET", "/collections")

    assert result == {}
    assert attempts["count"] == 3


def test_http_request_does_not_retry_http_errors(monkeypatch):
    attempts = {"count": 0}

    def fake_urlopen(req, timeout=None):
        attempts["count"] += 1
        raise service.urllib_error.HTTPError(req.full_url, 400, "Bad Request", None, None)

    monkeypatch.setattr(service.urllib_request, "urlopen", fake_urlopen)
    monkeypatch.setattr(service.time, "sleep", lambda seconds: None)

    transport = service._QdrantHttp(url="https://example.qdrant.io:6333", api_key="key")

    with pytest.raises(service.urllib_error.HTTPError):
        transport.request("GET", "/collections")

    assert attempts["count"] == 1
