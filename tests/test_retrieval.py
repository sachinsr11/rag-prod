from types import SimpleNamespace

import pytest

from indexing.models import IndexedChunk
from retrieval import service
from retrieval.models import RetrievedChunk

_EMBEDDING_SIZE = 1024


def _query_vector() -> list[float]:
    return [0.1] * _EMBEDDING_SIZE


def _axis_vector(axis: int) -> list[float]:
    vector = [0.0] * _EMBEDDING_SIZE
    vector[axis] = 1.0
    return vector


def _indexed_chunk(
    chunk_id: str = "chunk-1",
    text: str = "A research passage.",
    embedding: list[float] | None = None,
) -> IndexedChunk:
    return IndexedChunk(
        document_id="document-1",
        chunk_id=chunk_id,
        text=text,
        start_page=1,
        end_page=2,
        metadata={"source_type": "pdf"},
        embedding=embedding if embedding is not None else _query_vector(),
    )


class FakeCohereClient:
    def __init__(self):
        self.embed_calls = []

    def embed(self, model, input_type, texts, embedding_types):
        self.embed_calls.append((model, input_type, texts, embedding_types))
        return SimpleNamespace(embeddings=SimpleNamespace(float_=[_query_vector()]))


class FakeStorageService:
    def __init__(self):
        self.calls = []
        self.points: list[IndexedChunk] = []
        self.error: Exception | None = None

    def search(self, query_embedding, top_k=5):
        self.calls.append((query_embedding, top_k))
        if self.error:
            raise self.error
        return list(self.points)


@pytest.fixture
def cohere_client(monkeypatch):
    fake = FakeCohereClient()
    monkeypatch.setattr(service.cohere, "ClientV2", lambda api_key: fake)
    monkeypatch.setenv("COHERE_API_KEY", "test-key")
    return fake


@pytest.fixture
def storage(monkeypatch):
    fake = FakeStorageService()
    monkeypatch.setattr(service, "storage_service", SimpleNamespace(search=fake.search))
    return fake


def test_invalid_question_is_rejected(storage):
    for question in ["", "   ", 42]:
        with pytest.raises(ValueError, match="question"):
            service.retrieve(question)

    assert storage.calls == []


def test_invalid_limit_is_rejected():
    for limit in [0, -1, True, 2.5, "10"]:
        with pytest.raises(ValueError, match="limit"):
            service.retrieve("A question?", limit=limit)


def test_successful_retrieval_preserves_source_information(cohere_client, storage):
    storage.points = [
        _indexed_chunk(),
        _indexed_chunk(chunk_id="chunk-2", text="Another passage."),
    ]

    results = service.retrieve("What is the method?")

    assert all(isinstance(result, RetrievedChunk) for result in results)
    first = results[0]
    assert first.document_id == "document-1"
    assert first.chunk_id == "chunk-1"
    assert first.text == "A research passage."
    assert first.start_page == 1
    assert first.end_page == 2
    assert first.metadata == {"source_type": "pdf"}
    assert results[1].chunk_id == "chunk-2"
    assert results[1].text == "Another passage."


def test_query_embedding_uses_query_input_type(cohere_client, storage):
    service.retrieve("What is the method?", limit=100)

    model, input_type, texts, embedding_types = cohere_client.embed_calls[0]
    assert len(cohere_client.embed_calls) == 1
    assert model == "embed-english-v3.0"
    assert input_type == "search_query"
    assert texts == ["What is the method?"]
    assert embedding_types == ["float"]


def test_storage_search_receives_embedding_and_limit(cohere_client, storage):
    service.retrieve("A question?")

    query_embedding, top_k = storage.calls[0]
    assert len(storage.calls) == 1
    assert query_embedding == _query_vector()
    assert top_k == 100

    service.retrieve("Another question?", limit=50)

    assert storage.calls[1][0] == _query_vector()
    assert storage.calls[1][1] == 50


def test_score_is_cosine_similarity_to_query(monkeypatch, storage):
    monkeypatch.setattr(service, "_embed_question", lambda text: _axis_vector(0))
    storage.points = [
        _indexed_chunk(chunk_id="identical", embedding=_axis_vector(0)),
        _indexed_chunk(chunk_id="orthogonal", embedding=_axis_vector(1)),
    ]

    results = {result.chunk_id: result.score for result in service.retrieve("q")}

    assert results["identical"] == pytest.approx(1.0)
    assert results["orthogonal"] == pytest.approx(0.0)


def test_empty_retrieval_returns_empty_list(cohere_client, storage):
    assert service.retrieve("Unanswerable question?") == []


def test_embedding_failure_is_wrapped_and_returns_no_partial_results(
    monkeypatch, storage
):
    def embed_question(text):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(service, "_embed_question", embed_question)

    with pytest.raises(service.RetrievalError, match="embed"):
        service.retrieve("A question?")

    assert storage.calls == []


def test_missing_api_key_fails_before_any_provider_call(monkeypatch, storage):
    monkeypatch.delenv("COHERE_API_KEY", raising=False)

    with pytest.raises(service.RetrievalError, match="embed"):
        service.retrieve("A question?")

    assert storage.calls == []


def test_storage_failure_is_wrapped_and_returns_no_partial_results(
    cohere_client, storage
):
    storage.error = RuntimeError("connection lost")

    with pytest.raises(service.RetrievalError, match="search"):
        service.retrieve("A question?")
