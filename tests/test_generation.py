from types import SimpleNamespace

import pytest

from generation import service
from generation.models import Citation, GenerationResult
from retrieval.models import RetrievedChunk


def _retrieved_chunk(
    number: int,
    text: str = "A research passage.",
) -> RetrievedChunk:
    return RetrievedChunk(
        document_id=f"document-{number}",
        chunk_id=f"chunk-{number}",
        text=text,
        start_page=number,
        end_page=number + 1,
        metadata={"source_type": "pdf"},
        score=0.5,
    )


class FakeGenaiClient:
    def __init__(self):
        self.calls = []
        self.response_text = "A grounded answer [1]."
        self.error = None

    @property
    def models(self):
        return self

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.error:
            raise self.error
        return SimpleNamespace(text=self.response_text)


@pytest.fixture
def gemini_client(monkeypatch):
    fake = FakeGenaiClient()
    monkeypatch.setattr(service.genai, "Client", lambda api_key: fake)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    return fake


def test_invalid_question_is_rejected(gemini_client):
    for question in ["", "   ", 42]:
        with pytest.raises(ValueError, match="question"):
            service.generate(question, [_retrieved_chunk(1)])

    assert gemini_client.calls == []


def test_invalid_chunks_are_rejected(gemini_client):
    with pytest.raises(ValueError, match="chunks"):
        service.generate("A question?", "not a list")

    with pytest.raises(ValueError, match="chunks"):
        service.generate("A question?", ["not a chunk"])

    assert gemini_client.calls == []


def test_empty_chunks_return_insufficient_answer_without_provider_call(gemini_client):
    result = service.generate("A question?", [])

    assert result == GenerationResult(
        answer=service._INSUFFICIENT_CONTEXT_ANSWER,
        citations=[],
    )
    assert gemini_client.calls == []


def test_answer_is_preserved_and_citations_map_to_supplied_chunks(gemini_client):
    chunks = [
        _retrieved_chunk(1, text="First passage."),
        _retrieved_chunk(2, text="Second passage."),
    ]
    gemini_client.response_text = "Claim one [2]. Claim two [1]. Repeat [2]."

    result = service.generate("What holds?", chunks)

    assert result.answer == "Claim one [2]. Claim two [1]. Repeat [2]."
    assert result.citations == [
        Citation(
            chunk_id="chunk-2",
            document_id="document-2",
            start_page=2,
            end_page=3,
        ),
        Citation(
            chunk_id="chunk-1",
            document_id="document-1",
            start_page=1,
            end_page=2,
        ),
    ]


def test_unknown_and_missing_markers_produce_no_invented_citations(gemini_client):
    chunks = [_retrieved_chunk(1)]

    gemini_client.response_text = "Cites an unknown passage [9]."
    assert service.generate("q?", chunks).citations == []

    gemini_client.response_text = "Answers without any markers."
    assert service.generate("q?", chunks).citations == []


def test_prompt_contains_question_and_numbered_passages(gemini_client):
    chunks = [
        _retrieved_chunk(1, text="First passage."),
        _retrieved_chunk(2, text="Second passage."),
    ]

    service.generate("What is the method?", chunks)

    contents = gemini_client.calls[0]["contents"]
    assert "Question: What is the method?" in contents
    assert "[1] First passage." in contents
    assert "[2] Second passage." in contents


def test_model_and_system_instruction_are_passed_to_provider(
    gemini_client, monkeypatch
):
    service.generate("A question?", [_retrieved_chunk(1)])

    call = gemini_client.calls[0]
    assert call["model"] == "gemini-3.5-flash-lite"
    assert call["config"].system_instruction == service._SYSTEM_INSTRUCTION

    monkeypatch.setenv("GEMINI_MODEL", "gemini-custom")
    service.generate("Another question?", [_retrieved_chunk(1)])

    assert gemini_client.calls[1]["model"] == "gemini-custom"


def test_missing_api_key_fails_without_provider_call(monkeypatch, gemini_client):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(service.GenerationError, match="generate"):
        service.generate("A question?", [_retrieved_chunk(1)])

    assert gemini_client.calls == []


def test_provider_error_is_wrapped_and_returns_no_partial_results(gemini_client):
    gemini_client.error = RuntimeError("provider unavailable")

    with pytest.raises(service.GenerationError, match="generate"):
        service.generate("A question?", [_retrieved_chunk(1)])


def test_empty_answer_is_wrapped_as_generation_error(gemini_client):
    gemini_client.response_text = ""

    with pytest.raises(service.GenerationError, match="generate"):
        service.generate("A question?", [_retrieved_chunk(1)])


def test_extract_citations_ignores_out_of_range_and_duplicate_markers():
    chunks = [_retrieved_chunk(number) for number in range(1, 4)]

    citations = service._extract_citations("[3] then [1], [3] again, [0] and [4]", chunks)

    assert [citation.chunk_id for citation in citations] == ["chunk-3", "chunk-1"]
