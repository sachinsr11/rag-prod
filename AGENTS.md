# AGENTS.md

This repository follows a plan-first workflow.

## Project Documents

Before implementing new functionality, consult:

- `docs/VISION.md` — project goals and scope.
- `docs/ARCHITECTURE.md` — system responsibilities and module boundaries.

Treat these documents as the source of truth.

Do not introduce changes that conflict with them unless explicitly requested.

## Development Workflow

For every module:

1. Design
2. Review
3. Implement
4. Test
5. Commit

Do not skip directly to implementation for major features.

## Architecture Rules

- Respect the responsibilities defined in `docs/ARCHITECTURE.md`.
- Do not introduce technologies into architectural discussions.
- Keep modules focused on a single responsibility.
- Prefer composition over unnecessary abstractions.
- Keep implementations simple until complexity is justified.

## Implementation Philosophy

- Build the simplest solution that satisfies the current requirements.
- Avoid speculative abstractions.
- Do not introduce interfaces, factories, or strategy patterns until there are multiple implementations.
- Keep public APIs small and explicit.
- Favor readability over cleverness.

## Project Scope

This is a backend-first showcase project for research paper RAG.

The objective is clean engineering and modular design—not feature completeness.

When in doubt, choose the simpler implementation.

## Technology Decisions

Technology choices are made module-by-module.

Do not assume specific databases, embedding models, retrieval algorithms, or LLM providers unless they have already been selected.