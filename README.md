# RAG pipeline

Hybrid search over a private document corpus, with cited answers and document-level access control.

## Setup

Runs on Windows with an NVIDIA GPU, or on an Apple Silicon Mac.

1. Check the machine.
   - Windows: `powershell -ExecutionPolicy Bypass -File scripts\preflight.ps1`
   - Mac: `bash scripts/preflight.sh`
2. Copy `.env.example` to `.env`. Set `RAG_PROFILE` to the value the check printed, and set `QDRANT_VERSION`.
3. `uv sync`
4. `docker compose up -d`

## Tests

`uv run pytest -q -m "not slow"`

Settings are in `config/`. Design choices are in `docs/decisions.md`.
