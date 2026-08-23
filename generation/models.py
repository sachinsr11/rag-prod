from dataclasses import dataclass, field


@dataclass(frozen=True)
class Citation:
    chunk_id: str
    document_id: str
    start_page: int
    end_page: int


@dataclass(frozen=True)
class GenerationResult:
    answer: str
    citations: list[Citation] = field(default_factory=list)
