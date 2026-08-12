from dotenv import load_dotenv
import os

import cohere

from ingestion.models import DocumentChunk

from .models import IndexedChunk

_EMBEDDING_MODEL = "embed-english-v3.0"

load_dotenv()

def index(chunks: list[DocumentChunk]) -> list[IndexedChunk]:
    """Generate searchable embeddings for ingestion chunks."""
    _validate_chunks(chunks)
    embeddings = _embed_texts([chunk.text for chunk in chunks])
    _validate_embeddings(embeddings, len(chunks))

    return [
        IndexedChunk(
            document_id=chunk.document_id,
            chunk_id=chunk.chunk_id,
            text=chunk.text,
            start_page=chunk.start_page,
            end_page=chunk.end_page,
            metadata=chunk.metadata,
            embedding=list(embedding),
        )
        for chunk, embedding in zip(chunks, embeddings)
    ]


def _validate_chunks(chunks: list[DocumentChunk]) -> None:
    if not chunks:
        raise ValueError("chunks must not be empty")

    for chunk in chunks:
        if not isinstance(chunk, DocumentChunk):
            raise TypeError("chunks must contain DocumentChunk objects")

    document_id = chunks[0].document_id
    for chunk in chunks:
        if not chunk.text.strip():
            raise ValueError("chunk text must not be empty")
        if (
            not isinstance(chunk.start_page, int)
            or not isinstance(chunk.end_page, int)
            or chunk.start_page < 1
            or chunk.end_page < chunk.start_page
        ):
            raise ValueError("chunk page range is invalid")
        if chunk.document_id != document_id:
            raise ValueError("all chunks must belong to the same document")


def _embed_texts(texts: list[str]) -> list[list[float]]:
    api_key = os.environ.get("COHERE_API_KEY")
    if not api_key:
        raise RuntimeError("COHERE_API_KEY is not set")

    try:
        client = cohere.ClientV2(api_key=api_key)
        response = client.embed(
            model=_EMBEDDING_MODEL,
            input_type="search_document",
            texts=texts,
            embedding_types=["float"],
        )
        embeddings = response.embeddings.float_
        if embeddings is None:
            raise RuntimeError("Cohere returned no float embeddings")
        return embeddings
    except Exception as error:
        if isinstance(error, RuntimeError) and str(error).startswith("Cohere returned"):
            raise
        raise RuntimeError("Cohere embedding generation failed") from error


def _validate_embeddings(embeddings: list[list[float]], expected_count: int) -> None:
    if len(embeddings) != expected_count:
        raise RuntimeError("Cohere returned an unexpected number of embeddings")

    dimension = len(embeddings[0])
    if dimension == 0 or any(len(embedding) != dimension for embedding in embeddings):
        raise RuntimeError("Cohere returned embeddings with inconsistent dimensions")
