# quantdiff

**Pytest for Local AI** — fast regression testing and quantization diffing CLI (`quantdiff` / `qd`) for local LLMs.

## Quickstart (`v0.1.0`)

Install with [`uv`](https://docs.astral.sh/uv/) or `pip`:

```bash
uv tool install quantdiff
# or
pip install quantdiff
```

Scaffold a starter suite (`eval.yaml` + `schemas.py`):

```bash
qd init
```

Run an evaluation suite against a single local model:

```bash
qd run ollama:llama3.2:3b
```

Compare a baseline model against a quantized candidate and export a Markdown diff:

```bash
qd compare ollama:llama3.2:3b-q8_0 ollama:llama3.2:3b-q4_K_M --out diff.md
```

## Supported Backends & Assertions

- **Backends:** `ollama` (`/api/chat` NDJSON + `load_duration`), `llamacpp` (SSE + native `timings`), `openai` (OpenAI-compatible SSE `/v1/chat/completions`)
- **Assertions (`v0.1.0`):** `json_schema` (with Pydantic `schemas.py:Model` validation), `performance` (`min_tps`, `max_ttft_ms`, `max_total_ms`), `contains`, `not_contains`, `regex`
- **Exit Codes:** `0` pass, `1` assertion failure or regression, `2` config/target/schema error

## Development

Requires Python 3.11+ and `uv`:

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
