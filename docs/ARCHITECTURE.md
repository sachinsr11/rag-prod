# Architecture

*This document describes the system's structure at a conceptual level. It names
no technologies; every statement here remains valid if any implementation
technology changes. Goals and rationale live in the vision document; concrete
technology choices are recorded separately as they are made.*

## Overview

The system answers questions about a corpus of research papers. Papers are
processed into a searchable form once; each question is then answered by
retrieving the passages most relevant to it and composing a response in which
every claim is traceable to a cited source passage.

The system consists of two paths that never communicate directly: an indexing
path, which runs when papers are added, and a query path, which runs when a
question is asked. The paths meet only at Storage.

## System Boundary

**Inputs**

- Research papers, as PDF documents
- Questions, in natural language

**Outputs**

- Answers grounded in the corpus, with citations to source passages
- Evaluation results describing retrieval and answer quality
- Operational information describing system behavior

**Outside the boundary**

- Presentation and user identity: the system's interface is programmatic
- External model capabilities the system depends on but does not implement —
  text embedding and language generation — accessed only through module
  contracts

The system is a single deployable unit.

## High-Level Pipeline

    Indexing path:  Research Paper → Ingestion → Indexing → Storage
    Query path:     Question → Retrieval → Generation → Answer + Citations

Storage is the only point of contact between the two paths: the indexing path
writes what the query path later reads.

Evaluation and Monitoring are supporting responsibilities, not stages in either
path. Evaluation measures the quality of retrieval and generation; Monitoring
observes the behavior of both paths.

## Core Responsibilities

Each module has exactly one responsibility. Modules are described by what they
consume and produce, never by how they work.

| Module     | Responsibility                                                       | Consumes                          | Produces                    |
|------------|----------------------------------------------------------------------|-----------------------------------|-----------------------------|
| Ingestion  | Turn raw papers into clean, well-formed documents                    | Research papers                   | Documents                   |
| Indexing   | Divide documents into chunks and compute their searchable form       | Documents                         | Indexed Chunks              |
| Storage    | Persist indexed chunks together with their source references         | Indexed Chunks                    | Retrieved Chunks (on query) |
| Retrieval  | Select the chunks most relevant to a question                        | Question                          | Retrieved Chunks            |
| Generation | Assemble context and compose a grounded answer with citations        | Question, Retrieved Chunks        | Grounded Answer             |
| Evaluation | Measure retrieval and answer quality                                 | Questions, answers, references    | Evaluation results          |
| Monitoring | Observe the behavior and performance of both paths                   | Operational events                | Operational information      |

These modules cluster the capabilities named in the vision document: Indexing
covers chunking and embedding generation; Generation covers context assembly,
answer composition, and citation generation. Capabilities planned for later —
hybrid retrieval and reranking — are strategies *inside* Retrieval, not new
modules. Introducing them does not change this architecture.

## Data Flow

The objects below are the system's vocabulary. They are described by what they
represent, not by how they are structured.

Indexing path:  Research Paper → Document → Chunk → Indexed Chunk
Query path:     Question → Retrieved Chunk → Grounded Answer

- **Research Paper** — an incoming paper; the unit of ingestion.
- **Document** — a paper's clean text together with its identifying information.
- **Chunk** — a contiguous passage of a document; the unit of indexing and
  retrieval.
- **Indexed Chunk** — a chunk in its searchable form, carrying a reference to
  its location in the source paper.
- **Retrieved Chunk** — an indexed chunk selected as relevant to a question,
  retaining its source reference for citation.
- **Grounded Answer** — the composed response to a question, whose citations
  resolve to source locations.

The indexing path writes Indexed Chunks; the query path reads them. No other
object crosses between the paths.

## Architectural Principles

- **Single responsibility.** Each module does one thing; its name states it.
- **Explicit boundaries.** Modules interact only through the artifacts defined
  above. No module reaches inside another.
- **Replaceable implementations.** Any module's internals — including every
  technology it uses — can change without affecting other modules.
- **Independent testability.** Each module can be exercised alone, with its
  inputs supplied and its outputs checked.
- **Simplicity before optimization.** The simplest structure that satisfies the
  responsibilities wins; sophistication must be justified by measurement.
