# AGENT.md

Engineering rules and architecture contract for `llmcmp`.

## Project Identity

- **Name:** `llmcmp` (primary CLI) and `lcmp` (alias) — "Pytest for Local AI"
- **License:** Apache-2.0 (`LICENSE` and `NOTICE` must be preserved)
- **Runtime:** Python 3.11+
- **Package Manager & Tooling:** `uv`, `hatchling`, `ruff`, `pytest`, `respx`

## Target Architecture (`src/` layout)

- `src/llmcmp/models.py` — immutable Pydantic v2 contracts
- `src/llmcmp/loader.py` — YAML parser, case filter (`filter_suite_cases`), target parser, `importlib` Pydantic schema resolver
- `src/llmcmp/validator.py` — static offline suite, regex, and Pydantic schema validator
- `src/llmcmp/doctor.py` — local inference server and environment diagnostics
- `src/llmcmp/templates.py` — built-in `lcmp init --template` starter templates
- `src/llmcmp/preflight.py` — pre-flight server health and model availability probes
- `src/llmcmp/backends/` — `base.py` (Protocol + shared `httpx.AsyncClient`), `openai_compat.py` (SSE), `llamacpp.py` (SSE + native `timings`), `ollama.py` (`/api/chat` NDJSON + `load_duration`)
- `src/llmcmp/assertions/` — `base.py` (decorator registry), `text.py`, `schema.py`, `perf.py`, `tools.py`, `judge.py`
- `src/llmcmp/runner.py` — warm-up pass + `asyncio.Semaphore` concurrency control
- `src/llmcmp/diff.py` — baseline vs candidate regression and latency deltas
- `src/llmcmp/report.py` — Rich terminal table + Markdown/HTML export
- `src/llmcmp/card.py` — social-ready SVG and 2x Retina PNG scorecards (`Pillow`)
- `src/llmcmp/auth.py` — credential store (`0o600`) and browser/password/token authentication flows
- `src/llmcmp/sync.py` — privacy-preserving report sanitization and optional cloud run upload
- `src/llmcmp/cli.py` — Typer commands (`init`, `run`, `compare`, `render`, `validate`, `doctor`, `auth`)

## Hard Guardrails

- **Strict phase scope:** Modify or create only files requested in the active phase prompt. Do not refactor unrelated modules or invent future features early.
- **Zero bloat:** Never add third-party runtime dependencies without explicit approval (`pillow>=10.1,<12.0` is explicitly approved for PNG scorecard exports in `card.py`).
- **Shared HTTP lifecycle:** All backends must accept and share a single injected `httpx.AsyncClient` rather than instantiating clients per request.
- **Explicit over implicit:** Reject unknown config keys (`extra="forbid"`), avoid silent fallbacks, and preserve Apache-2.0 `LICENSE` and `NOTICE`.
- **Testing:** Mock all network streams with `respx`; no flaky live-server calls inside default `pytest`.

## Mandatory Verification Gate

Every phase must pass all three checks before completion:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

## Git & Versioning Convention

- **Commits:** Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`, `ci:`).
- **Tags:** Semantic tags per release (`v0.0.1`, `v0.1.0`, `v0.2.0`, `v0.3.0`, `v0.4.0`, `v0.5.0`).
