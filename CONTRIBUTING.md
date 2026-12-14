# Contributing to `llmcmp`

Thank you for contributing to `llmcmp` (`lcmp`) — **Pytest for Local AI**.

This guide covers local setup, codebase architecture, extension points, engineering standards, and the verification gate required before opening a pull request.

## Prerequisites & Local Setup

- **Python:** 3.11+
- **Package Manager:** [`uv`](https://docs.astral.sh/uv/)

```bash
git clone https://github.com/Ramraika-s/llmcmp.git
cd llmcmp
uv sync
uv run lcmp --help
uv run llmcmp --version
```

## Architecture Map (`src/llmcmp/`)

| Module / Package | Responsibility |
| --- | --- |
| `src/llmcmp/models.py` | Immutable Pydantic v2 data contracts (`StrictModel`, `AssertionSpec`, `SuiteRunReport`, `ComparisonReport`) |
| `src/llmcmp/loader.py` | YAML suite parser, target shorthand parser, `importlib` Pydantic schema resolver |
| `src/llmcmp/preflight.py` | Pre-flight server health and model availability probes |
| `src/llmcmp/backends/` | `InferenceBackend` Protocol and shared `httpx.AsyncClient` factory (`base.py`), `openai_compat.py` (SSE), `llamacpp.py` (SSE + native `timings`), `ollama.py` (`/api/chat` NDJSON + `load_duration`) |
| `src/llmcmp/assertions/` | Decorator registry (`base.py`), `text.py`, `schema.py`, `perf.py`, `tools.py`, `judge.py` |
| `src/llmcmp/runner.py` | Warm-up pass and `asyncio.Semaphore` concurrency control |
| `src/llmcmp/diff.py` | Baseline vs. candidate regression and latency deltas |
| `src/llmcmp/report.py` | Rich terminal tables and Markdown/HTML/JSON export |
| `src/llmcmp/card.py` | Social-ready SVG and 2x Retina PNG scorecards (`Pillow`) |
| `src/llmcmp/cli.py` | Typer CLI commands (`init`, `run`, `compare`, `render`) |

## How to Extend `llmcmp`

### Adding a New Assertion

1. **Define the spec model:** In `src/llmcmp/models.py`, add a frozen Pydantic model inheriting from `StrictModel` with a `type: Literal["<name>"] = "<name>"` discriminator, add it to the `AssertionSpec` union, and export it in `__all__`.
2. **Implement the evaluator:** Create or update a module under `src/llmcmp/assertions/` with a sync or async handler `(spec, result: RunResult, ctx: AssertionContext) -> AssertionOutcome` decorated with `@register_assertion("<name>")` from `llmcmp.assertions.base`.
3. **Register on import:** Import the new module in `src/llmcmp/assertions/__init__.py` so the decorator runs when `llmcmp.assertions` is imported.
4. **Add tests:** Add unit tests in `tests/` covering pass/fail cases and strict schema validation (`extra="forbid"`).

### Adding a New Backend

1. **Register the backend kind:** Add the enum member to `BackendKind` in `src/llmcmp/models.py` and wire target parsing/default URLs in `src/llmcmp/loader.py`.
2. **Implement `InferenceBackend`:** Create a module under `src/llmcmp/backends/` implementing `generate` and `warmup` from the `InferenceBackend` Protocol (`src/llmcmp/backends/base.py`). Accept and reuse the injected shared `httpx.AsyncClient` — never instantiate per-request clients. Wire the adapter into `create_backend()` in `src/llmcmp/backends/base.py`.
3. **Add pre-flight probes:** Add server health and model availability checks in `src/llmcmp/preflight.py`.
4. **Add tests:** Mock all HTTP streams and error responses in `tests/` using `respx`.

## Engineering Standards & Dependency Policy

- **Zero-bloat dependency policy:** Core runtime dependencies are intentionally minimal (`httpx`, `pillow`, `pydantic`, `pyyaml`, `rich`, `typer`). Open an issue to discuss and get approval for any new runtime dependency before opening a PR.
- **No live network calls in default `pytest`:** Mock all HTTP, SSE, and NDJSON streams with `respx` so the test suite remains fast and deterministic offline.
- **Strict typing & data contracts:** Use Python 3.11+ type annotations (`from __future__ import annotations`, built-in generics, `|`) and inherit all data models from `StrictModel` (`frozen=True`, `extra="forbid"`). Reject unknown configuration keys explicitly rather than adding silent fallbacks.
- **Shared HTTP lifecycle:** All backends must reuse the injected `httpx.AsyncClient`.

## Mandatory Verification Gate

Every PR must pass all three checks (matching `.github/workflows/ci.yml`):

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

## Commits & Licensing

- **Commits:** Follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `test:`, `docs:`, `chore:`, `ci:`).
- **License:** All contributions are licensed under the Apache License, Version 2.0 (see Section 5 of [LICENSE](LICENSE)).
- **Notices:** Preserve [LICENSE](LICENSE) and [NOTICE](NOTICE) intact, including the `llmcmp` trademark notice in `NOTICE`.
