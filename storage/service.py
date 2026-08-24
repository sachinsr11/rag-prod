import json
import os
import time
import uuid
from numbers import Real
from urllib import error as urllib_error
from urllib import request as urllib_request

from dotenv import load_dotenv

from indexing.models import IndexedChunk

_EMBEDDING_SIZE = 1024
_COLLECTION_NAME = "research_papers"
_POINT_ID_NAMESPACE = uuid.NAMESPACE_URL
_DISTANCE = "Cosine"
_REQUEST_TIMEOUT = 60
_RETRY_ATTEMPTS = 4
_RETRY_BACKOFF_SECONDS = 1.0

load_dotenv()


class StorageError(Exception):
    """Raised when a storage operation fails."""


class _QdrantHttp:
    """Minimal Qdrant REST transport built on stdlib urllib.

    qdrant-client's httpx transport intermittently aborts TLS connections
    (WinError 10054) against Qdrant Cloud; stdlib urllib is unaffected.
    """

    def __init__(self, url: str, api_key: str) -> None:
        self.url = url.rstrip("/")
        self.api_key = api_key

    def request(self, method: str, path: str, body: dict | None = None) -> dict:
        data = None
        headers = {"api-key": self.api_key}
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"

        for attempt in range(_RETRY_ATTEMPTS):
            try:
                req = urllib_request.Request(
                    self.url + path,
                    data=data,
                    headers=headers,
                    method=method,
                )
                with urllib_request.urlopen(req, timeout=_REQUEST_TIMEOUT) as response:
                    payload = response.read().decode("utf-8")
                return json.loads(payload) if payload else {}
            except urllib_error.HTTPError:
                raise
            except urllib_error.URLError as error:
                if not isinstance(error.reason, OSError) or attempt == _RETRY_ATTEMPTS - 1:
                    raise
                time.sleep(_RETRY_BACKOFF_SECONDS * (attempt + 1))


def setup_collection() -> None:
    """Create the storage collection if it does not exist yet."""
    client = _client()
    try:
        collections = client.request("GET", "/collections")
        existing = {
            collection["name"]
            for collection in collections["result"]["collections"]
        }
        if _COLLECTION_NAME not in existing:
            client.request(
                "PUT",
                f"/collections/{_COLLECTION_NAME}",
                body={"vectors": {"size": _EMBEDDING_SIZE, "distance": _DISTANCE}},
            )
    except Exception as error:
        raise StorageError("failed to set up collection") from error


def store(chunks: list[IndexedChunk]) -> None:
    """Persist indexed chunks, upserting by chunk_id."""
    _validate_chunks(chunks)
    client = _client()
    try:
        client.request(
            "PUT",
            f"/collections/{_COLLECTION_NAME}/points?wait=true",
            body={
                "points": [
                    {
                        "id": _point_id(chunk.chunk_id),
                        "vector": chunk.embedding,
                        "payload": {
                            "document_id": chunk.document_id,
                            "chunk_id": chunk.chunk_id,
                            "text": chunk.text,
                            "start_page": chunk.start_page,
                            "end_page": chunk.end_page,
                            "metadata": chunk.metadata,
                        },
                    }
                    for chunk in chunks
                ]
            },
        )
    except Exception as error:
        raise StorageError("failed to store chunks") from error


def search(query_embedding: list[float], top_k: int = 5) -> list[IndexedChunk]:
    """Return the stored chunks most similar to the query embedding."""
    _validate_query(query_embedding, top_k)
    client = _client()
    try:
        response = client.request(
            "POST",
            f"/collections/{_COLLECTION_NAME}/points/query",
            body={
                "query": query_embedding,
                "limit": top_k,
                "with_payload": True,
                "with_vector": True,
            },
        )
    except Exception as error:
        raise StorageError("failed to search chunks") from error

    points = response["result"]["points"]
    return [
        IndexedChunk(
            document_id=point["payload"].get("document_id", ""),
            chunk_id=point["payload"].get("chunk_id", "") or str(point["id"]),
            text=point["payload"].get("text", ""),
            start_page=point["payload"].get("start_page", 0),
            end_page=point["payload"].get("end_page", 0),
            metadata=point["payload"].get("metadata", {}),
            embedding=list(point.get("vector") or []),
        )
        for point in points
    ]


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_POINT_ID_NAMESPACE, chunk_id))


_client_instance: _QdrantHttp | None = None


def _client() -> _QdrantHttp:
    """Return the process-wide Qdrant transport, creating it on first use."""
    global _client_instance
    if _client_instance is None:
        url = os.environ.get("QDRANT_URL")
        api_key = os.environ.get("QDRANT_API_KEY")
        if not url or not api_key:
            raise StorageError("QDRANT_URL and QDRANT_API_KEY must be set")
        _client_instance = _QdrantHttp(url=url, api_key=api_key)
    return _client_instance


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
