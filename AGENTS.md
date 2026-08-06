# Before You Start

Read these documents first:

1. `docs/VISION.md`
2. `docs/ARCHITECTURE.md`

These are the source of truth.

- `VISION.md` explains **why** the project exists.
- `ARCHITECTURE.md` explains **how the system is organized**.

Do not implement features that contradict either document unless explicitly instructed.

---

# Project Philosophy

This is a backend-first showcase project demonstrating production-inspired RAG engineering.

The goal is **clean engineering**, not the largest feature set.

When several solutions are possible, choose the simplest one that satisfies the current requirements.

Avoid solving problems that do not exist yet.

---

# Development Workflow

Every module follows the same workflow:

1. Design
2. Review
3. Implement
4. Test
5. Commit

During planning:
- Challenge assumptions.
- Suggest improvements.
- Identify unnecessary complexity.

During implementation:
- Follow the approved design.
- Do not redesign the module unless requested.

---

# Architecture Rules

Respect the module responsibilities defined in `docs/ARCHITECTURE.md`.

Current modules:

- Ingestion
- Indexing
- Storage
- Retrieval
- Generation
- Evaluation
- Monitoring

Do not introduce responsibilities that belong to another module.

---

# Implementation Guidelines

- Keep modules focused on a single responsibility.
- Keep public APIs small and explicit.
- Prefer private helper functions over unnecessary files.
- Prefer composition over inheritance.
- Avoid interfaces, factories, strategy patterns, or generic abstractions until there are multiple implementations.
- Build working software before optimizing.

---

# Technology Decisions

Technology choices are made when their module is implemented.

Do not assume:

- embedding models
- vector databases
- retrieval algorithms
- rerankers
- LLM providers

unless they have already been selected.

The architecture should remain valid regardless of technology.

---

# Coding Style

- Write readable code.
- Prefer clarity over cleverness.
- Keep functions reasonably small.
- Raise clear exceptions.
- Preserve deterministic behavior whenever possible.

---

# Testing

Every completed module should include basic verification before moving to the next module.

Prefer simple, focused tests over excessive test scaffolding.

---

# Documentation

Do not create additional design documents unless explicitly requested.

The repository should primarily grow through code.

Keep documentation concise.
