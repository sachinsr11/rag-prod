import os
import re

from dotenv import load_dotenv
from google import genai
from google.genai import types

from retrieval.models import RetrievedChunk

from .models import Citation, GenerationResult

_DEFAULT_MODEL = "gemini-3.5-flash-lite"

_INSUFFICIENT_CONTEXT_ANSWER = (
    "The answer cannot be determined from the provided papers."
)

_SYSTEM_INSTRUCTION = """You answer questions about research papers using only \
the numbered passages provided.

Rules:
- Base your answer only on the information contained in the provided passages.
- Support claims with bracketed citation markers like [1] or [2] that refer to \
the passage numbers.
- If the passages do not contain enough evidence, reply exactly: \
"The answer cannot be determined from the provided papers."
- Never invent facts, citations, or page numbers."""

_CITATION_PATTERN = re.compile(r"\[(\d+)\]")

load_dotenv()


class GenerationError(Exception):
    """Raised when a generation operation fails."""


def generate(question: str, chunks: list[RetrievedChunk]) -> GenerationResult:
    """Compose a grounded answer with citations from retrieved chunks."""
    _validate_question(question)
    _validate_chunks(chunks)

    if not chunks:
        return GenerationResult(answer=_INSUFFICIENT_CONTEXT_ANSWER, citations=[])

    try:
        answer = _call_model(_build_prompt(question, chunks))
    except Exception as error:
        raise GenerationError("failed to generate answer") from error

    return GenerationResult(
        answer=answer,
        citations=_extract_citations(answer, chunks),
    )


def _build_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    passages = "\n\n".join(
        f"[{number}] {chunk.text}" for number, chunk in enumerate(chunks, start=1)
    )
    return f"Question: {question}\n\nPassages:\n{passages}"


def _call_model(prompt: str) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")

    model = os.environ.get("GEMINI_MODEL") or _DEFAULT_MODEL
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=_SYSTEM_INSTRUCTION),
    )
    if not response.text:
        raise RuntimeError("Gemini returned an empty answer")
    return response.text


def _extract_citations(answer: str, chunks: list[RetrievedChunk]) -> list[Citation]:
    citations: list[Citation] = []
    cited_numbers: set[int] = set()
    for match in _CITATION_PATTERN.finditer(answer):
        number = int(match.group(1))
        if number < 1 or number > len(chunks) or number in cited_numbers:
            continue
        cited_numbers.add(number)
        chunk = chunks[number - 1]
        citations.append(
            Citation(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                start_page=chunk.start_page,
                end_page=chunk.end_page,
            )
        )
    return citations


def _validate_question(question: str) -> None:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")


def _validate_chunks(chunks: list[RetrievedChunk]) -> None:
    if not isinstance(chunks, list) or not all(
        isinstance(chunk, RetrievedChunk) for chunk in chunks
    ):
        raise ValueError("chunks must be a list of RetrievedChunk objects")
