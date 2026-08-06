# RAG Production Showcase

A backend-first retrieval-augmented generation system for answering questions
over research papers, with answers grounded in retrieved passages and traceable
citations.

This project is a production-inspired engineering showcase. The goal is not to
build the largest possible RAG feature set, but to build a clean, modular system
whose behavior can be understood, tested, measured, and extended over time.

## Purpose

Research papers are dense, long-form documents. Answering questions across them
requires more than keyword search and more discipline than an unconstrained chat
interface. This project treats RAG as a serious backend workload:

- ingest research papers from PDF files
- split extracted text into source-aware chunks
- make chunks searchable
- retrieve passages relevant to a question
- generate grounded answers
- attach citations that point back to source passages
- evaluate retrieval and answer quality
- observe system behavior through monitoring

## Architecture

The system is organized around two independent paths that meet only at storage:

```text
Indexing path: Research Paper -> Ingestion -> Indexing -> Storage
Query path:    Question -> Retrieval -> Generation -> Answer + Citations
```

Evaluation and monitoring are supporting responsibilities. They measure quality
and observe behavior, but they are not stages in either path.

The core modules are:

| Module | Responsibility |
| --- | --- |
| Ingestion | Turn raw PDF papers into clean, well-formed documents or chunks. |
| Indexing | Divide documents into chunks and compute their searchable form. |
| Storage | Persist indexed chunks and their source references. |
| Retrieval | Select chunks most relevant to a natural-language question. |
| Generation | Compose grounded answers with citations from retrieved chunks. |
| Evaluation | Measure retrieval and answer quality. |
| Monitoring | Capture operational information about system behavior. |

See [docs/VISION.md](docs/VISION.md) and
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the source-of-truth project
direction.

## Current Status

The repository is in an early implementation stage. The ingestion module is the
first concrete module and currently supports:

- reading PDF bytes with `pypdf`
- extracting text page by page
- normalizing whitespace and control characters
- chunking text into page-aware document chunks
- assigning deterministic document and chunk identifiers
- validating ingestion output

Other architectural modules are intentionally not assumed until their designs and
technology choices are made.

## Repository Layout

```text
.
|-- docs/
|   |-- VISION.md
|   `-- ARCHITECTURE.md
|-- ingestion/
|   |-- models.py
|   |-- pdf_reader.py
|   `-- service.py
|-- tests/
|-- requirements.txt
`-- README.md
```

## Installation

Create and activate a virtual environment, then install dependencies:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

The current public ingestion entry point accepts PDF bytes and returns an
`IngestionResult` containing document metadata and chunks:

```python
from ingestion.service import ingest

with open("paper.pdf", "rb") as file:
    result = ingest(file.read())

print(result.document_id)
print(result.page_count)
print(len(result.chunks))
```

Each chunk includes:

- `document_id`
- `chunk_id`
- `text`
- `start_page`
- `end_page`
- `metadata`

## Development Principles

Project changes should follow the philosophy in `AGENTS.md`:

- keep modules focused on one responsibility
- prefer simple, explicit APIs
- avoid premature abstractions
- preserve deterministic behavior where possible
- test each completed module before moving to the next
- avoid technology assumptions until a module actually needs them

## Scope

Version 1 is focused on the minimal path from research papers to cited answers.
Features such as OCR, scanned-document extraction, table extraction,
authentication, user management, a user interface, distributed deployment, and
multi-modal RAG are intentionally out of scope for the first version.
