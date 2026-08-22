from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RetrievedChunk:
    document_id: str
    chunk_id: str
    text: str
    start_page: int
    end_page: int
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0
