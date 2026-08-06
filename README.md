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
interface. This project treats RAG as a serious backend workload: modular,
testable, measurable, and grounded in source passages.

## Project Docs

Start with these files before making design or implementation changes:

- [docs/VISION.md](docs/VISION.md): why the project exists and what success
  looks like
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how the system is organized and
  where module boundaries live
- [AGENTS.md](AGENTS.md): development workflow, implementation rules, and coding
  expectations

## Architecture

The system is organized around two independent paths that meet only at storage:

```text
Indexing path: Research Paper -> Ingestion -> Indexing -> Storage
Query path:    Question -> Retrieval -> Generation -> Answer + Citations
```

Evaluation and monitoring are supporting responsibilities. They measure quality
and observe behavior, but they are not stages in either path.

Core modules are Ingestion, Indexing, Storage, Retrieval, Generation,
Evaluation, and Monitoring. Their responsibilities are defined in the
architecture document.

## Current Status

The repository is in an early implementation stage. The ingestion module is the
first concrete module and currently supports:

- reading PDF bytes with `pypdf`
- extracting text page by page
- normalizing whitespace and control characters
- chunking extracted text into well-formed, page-aware document chunks
- assigning deterministic document and chunk identifiers
- validating ingestion output

Other architectural modules are intentionally not assumed yet.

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

Project changes should follow [AGENTS.md](AGENTS.md). In short: keep modules
focused, prefer simple explicit APIs, avoid premature abstractions, and test each
completed module before moving to the next.

## Scope

Version 1 is focused on the minimal path from research papers to cited answers.
For detailed scope and non-goals, see [docs/VISION.md](docs/VISION.md).
