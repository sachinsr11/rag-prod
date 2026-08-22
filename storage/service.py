import os
from numbers import Real

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from indexing.models import IndexedChunk

_EMBEDDING_SIZE = 1024
_COLLECTION_NAME = "research_papers"

load_dotenv()


class StorageError(Exception):
    """Raised when a storage operation fails."""


def store(chunks: list[IndexedChunk]) -> None:
    """Persist indexed chunks, upserting by chunk_id."""
    _validate_chunks(chunks)
    client = _client()
    try:
        _ensure_collection(client)
        client.upsert(
            collection_name=_COLLECTION_NAME,
            points=[
                PointStruct(
                    id=chunk.chunk_id,
                    vector=chunk.embedding,
                    payload={
                        "document_id": chunk.document_id,
                        "chunk_id": chunk.chunk_id,
                        "text": chunk.text,
                        "start_page": chunk.start_page,
                        "end_page": chunk.end_page,
                        "metadata": chunk.metadata,
                    },
                )
                for chunk in chunks
            ],
        )
    except Exception as error:
        raise StorageError("failed to store chunks") from error


def search(query_embedding: list[float], top_k: int = 5) -> list[IndexedChunk]:
    """Return the stored chunks most similar to the query embedding."""
    _validate_query(query_embedding, top_k)
    client = _client()
    try:
        _ensure_collection(client)
        response = client.query_points(
            collection_name=_COLLECTION_NAME,
            query=query_embedding,
            limit=top_k,
            with_payload=True,
            with_vectors=True,
        )
    except Exception as error:
        raise StorageError("failed to search chunks") from error

    return [
        IndexedChunk(
            document_id=point.payload.get("document_id", ""),
            chunk_id=point.payload.get("chunk_id", "") or str(point.id),
            text=point.payload.get("text", ""),
            start_page=point.payload.get("start_page", 0),
            end_page=point.payload.get("end_page", 0),
            metadata=point.payload.get("metadata", {}),
            embedding=list(point.vector or []),
        )
        for point in response.points
    ]


def _client() -> QdrantClient:
    url = os.environ.get("QDRANT_URL")
    api_key = os.environ.get("QDRANT_API_KEY")
    if not url or not api_key:
        raise StorageError("QDRANT_URL and QDRANT_API_KEY must be set")
    return QdrantClient(url=url, api_key=api_key)


def _ensure_collection(client: QdrantClient) -> None:
    if client.collection_exists(_COLLECTION_NAME):
        return
    client.create_collection(
        collection_name=_COLLECTION_NAME,
        vectors_config=VectorParams(size=_EMBEDDING_SIZE, distance=Distance.COSINE),
    )


def _validate_chunks(chunks: list[IndexedChunk]) -> None:
    if not chunks:
        raise ValueError("chunks must not be empty")

    for chunk in chunks:
        if not isinstance(chunk, IndexedChunk):
            raise TypeError("chunks must contain IndexedChunk objects")
        if not chunk.chunk_id:
            raise ValueError("chunk_id must not be empty")
        if not chunk.text.strip():
            raise ValueError("chunk text must not be empty")
        if (
            not isinstance(chunk.start_page, int)
            or not isinstance(chunk.end_page, int)
            or chunk.start_page < 1
            or chunk.end_page < chunk.start_page
        ):
            raise ValueError("chunk page range is invalid")
        if not isinstance(chunk.embedding, list) or len(chunk.embedding) != _EMBEDDING_SIZE:
            raise ValueError("chunk embedding must have size 1024")
        if not all(isinstance(value, Real) for value in chunk.embedding):
            raise TypeError("chunk embedding must contain numbers")


def _validate_query(query_embedding: list[float], top_k: int) -> None:
    if not isinstance(query_embedding, list) or not query_embedding:
        raise ValueError("query_embedding must be a non-empty list")
    if len(query_embedding) != _EMBEDDING_SIZE:
        raise ValueError("query_embedding must have size 1024")
    if not all(isinstance(value, Real) for value in query_embedding):
        raise TypeError("query_embedding must contain numbers")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
