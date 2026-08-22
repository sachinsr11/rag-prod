import os

import cohere
from dotenv import load_dotenv

from storage import service as storage_service

from .models import RetrievedChunk

_EMBEDDING_MODEL = "embed-english-v3.0"

load_dotenv()


class RetrievalError(Exception):
    """Raised when a retrieval operation fails."""


def retrieve(question: str, limit: int = 100) -> list[RetrievedChunk]:
    """Return the stored chunks most relevant to a question."""
    _validate_question(question)
    _validate_limit(limit)

    try:
        query_embedding = _embed_question(question)
    except Exception as error:
        raise RetrievalError("failed to embed question") from error

    try:
        indexed_chunks = storage_service.search(query_embedding, top_k=limit)
    except Exception as error:
        raise RetrievalError("failed to search chunks") from error

    return [
        RetrievedChunk(
            document_id=chunk.document_id,
            chunk_id=chunk.chunk_id,
            text=chunk.text,
            start_page=chunk.start_page,
            end_page=chunk.end_page,
            metadata=chunk.metadata,
            score=_cosine_similarity(query_embedding, chunk.embedding),
        )
        for chunk in indexed_chunks
    ]


def _embed_question(text: str) -> list[float]:
    api_key = os.environ.get("COHERE_API_KEY")
    if not api_key:
        raise RuntimeError("COHERE_API_KEY is not set")

    client = cohere.ClientV2(api_key=api_key)
    response = client.embed(
        model=_EMBEDDING_MODEL,
        input_type="search_query",
        texts=[text],
        embedding_types=["float"],
    )
    embeddings = response.embeddings.float_
    if not embeddings:
        raise RuntimeError("Cohere returned no float embeddings")
    return list(embeddings[0])


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot_product = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)


def _validate_question(question: str) -> None:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")


def _validate_limit(limit: int) -> None:
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError("limit must be a positive integer")
