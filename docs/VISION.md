# Vision

## Problem Statement

Research papers are difficult to explore. They are long, dense, and written for
specialists; a single question can span dozens of papers, and answering it well
means finding the right passages, not just the right documents. The tools
available for this are inadequate in opposite directions: keyword search is
literal and brittle, and general-purpose chat systems answer fluently without
grounding their claims in any source.

A system that answers questions over research papers must do two things at once:
find the passages that actually bear on the question, and make every claim in its
answer traceable to those passages. Retrieval-augmented generation (RAG) is the
natural response to this problem — but RAG systems are most often demonstrated as
scripts and notebooks that produce an answer once and resist change.

This project exists to treat the problem as a serious backend workload: not
whether a RAG system can answer a question, but whether it can be built to be
modular, measurable, and maintainable over time.

## Project Goal

Build a backend-first system that answers questions over a corpus of research
papers in PDF format, with every answer grounded in retrieved passages and every
claim traceable to a citation.

Engineering quality is a primary objective alongside functional correctness. The
system should be structured so that its behavior can be understood, evaluated,
and extended by engineers who did not write it. Correct answers are necessary but
not sufficient; how the system is built is part of what it is for.

## Guiding Principles

- **Simplicity before optimization.** Choose the simplest design that meets
  current requirements. Optimize only when measurement justifies it.
- **Modular architecture.** Each stage of the pipeline is a self-contained
  component with an explicit contract.
- **Clear module boundaries.** Components interact through defined interfaces,
  not shared internals. A change inside one module must not leak into others.
- **Extensibility.** Any pipeline component — ingestion, embedding, storage,
  retrieval, reranking, generation — can be replaced without modifying unrelated
  parts of the system.
- **Measurable quality.** Quality claims are backed by evaluation, not intuition.
  Components are designed to be measurable from the start, even where the
  evaluation capability itself is built later.
- **Maintainability.** The codebase must remain understandable as it grows.
  Complexity has to earn its place.
- **Incremental development.** Work proceeds in small, independently verifiable
  increments. Components are stabilized and tested before they are integrated.
- **Production-inspired practice.** Configuration, logging, error handling, and
  monitoring are treated as core concerns, even though this is not a deployed
  product.

## Scope

### Core Capabilities

The minimal path from papers to cited answers:

- Ingestion of research papers in PDF format
- Text chunking
- Embedding generation
- Vector storage
- Retrieval
- Context assembly
- LLM-based answer generation
- Citation generation

### Future Capabilities

Enhancements to quality and operability, added once the core path is stable:

- Hybrid retrieval
- Reranking
- Evaluation of retrieval and answer quality
- Monitoring of system behavior

## Out of Scope

The following features are intentionally excluded from version 1. They are
candidates for later work, not permanent exclusions:

- OCR and extraction from scanned documents
- Image understanding
- Table extraction
- Authentication
- User management
- User interface
- Distributed deployment
- Multi-modal RAG

Nothing in the system's design should preclude adding them later.

## Non-Goals

The following bound what this project is trying to be:

- **Not a production service.** The system applies production engineering
  discipline, but it is not operated as a service. Scaling, reliability
  engineering, and deployment automation are not objectives.
- **Not retrieval research.** Techniques are chosen for soundness and clarity,
  not novelty. The project does not aim to advance the state of the art.
- **Not a product.** There is no user-facing experience to design; the system's
  interface is its API.
- **Not a general-purpose document platform.** The system targets research
  papers. Generality is not pursued for its own sake.

## Success Criteria

The project is successful when:

- Each pipeline component has a stable, explicit contract and can be exercised
  and tested in isolation.
- Any pipeline component can be replaced by an alternative implementation without
  changes to unrelated components.
- A working path exists from ingested papers to answers, and every answer carries
  citations that trace back to specific source passages.
- Retrieval and answer quality are quantified through a repeatable evaluation
  process, so changes in quality are detectable rather than anecdotal.
- An engineer unfamiliar with the project can understand what the system does and
  why it is structured the way it is from the repository alone.
