# quantdiff

**Pytest for Local AI** — a fast regression-testing and quantization-diffing CLI (`quantdiff` / `qd`) for local LLMs.

## Overview

`quantdiff` helps you catch behavioral regressions, schema drift, tool-calling breakage, and throughput/latency changes across model versions, quantizations, and local inference backends (`openai`, `llamacpp`, `ollama`).

## Development

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
