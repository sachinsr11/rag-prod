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

The indexing path is under construction. Ingestion, Indexing, and Storage are
implemented and tested; work has not started on the query path.

Implemented modules:

- **Ingestion** — reads PDF bytes with `pypdf`, extracts text page by page,
  normalizes whitespace and control characters, chunks text into well-formed,
  page-aware document chunks, and assigns deterministic document and chunk
  identifiers.
- **Indexing** — turns ingestion chunks into searchable form by computing dense
  embeddings with Cohere's `embed-english-v3.0` model.
- **Storage** — persists indexed chunks in a Qdrant vector store and retrieves
  the most similar chunks for a query embedding.

Not yet implemented: Retrieval, Generation, Evaluation, and Monitoring.
Embedding, vector storage, and PDF parsing are the first concrete technology
choices; the remaining modules do not assume anything about future choices.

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
|-- indexing/
|   |-- models.py
|   `-- service.py
|-- storage/
|   `-- service.py
|-- tests/
|   |-- test_indexing.py
|   `-- test_storage.py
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

## Configuration

The implemented modules read their configuration from environment variables.
Copy a `.env` file or set them in the shell before running the pipeline:

| Variable        | Required by | Purpose                          |
|-----------------|-------------|----------------------------------|
| `COHERE_API_KEY`| Indexing    | Embedding generation API key     |
| `QDRANT_URL`    | Storage     | Qdrant server URL                |
| `QDRANT_API_KEY`| Storage     | Qdrant API key                   |

## Usage

The public entry points for the implemented path are `ingest`, `index`, `store`,
and `search`:

```python
from ingestion.service import ingest
from indexing.service import index
from storage.service import store, search

with open("paper.pdf", "rb") as file:
    result = ingest(file.read())

indexed = index(result.chunks)
store(indexed)

# Querying requires a query embedding produced for a search context
top_matches = search(query_embedding, top_k=5)
```

`ingest` returns an `IngestionResult` containing document metadata and chunks;
each chunk includes:

- `document_id`
- `chunk_id`
- `text`
- `start_page`
- `end_page`
- `metadata`

`index` returns `IndexedChunk` objects that add an `embedding` to each chunk.
`store` persists them upserting by `chunk_id`; `search` returns the stored chunks
most similar to the supplied query embedding.

## Development Principles

Project changes should follow [AGENTS.md](AGENTS.md). In short: keep modules
focused, prefer simple explicit APIs, avoid premature abstractions, and test each
completed module before moving to the next.

## Scope

Version 1 is focused on the minimal path from research papers to cited answers.
For detailed scope and non-goals, see [docs/VISION.md](docs/VISION.md).
