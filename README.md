# llmcmp

**Pytest for Local AI** — fast regression testing, quantization diffing, and CI gating (`llmcmp` / `lcmp`) for local LLMs.

Catch JSON schema drift, broken tool calling, instruction regressions, and TPS/TTFT latency changes when switching quantizations (e.g. `Q8_0` vs `Q4_K_M`), model checkpoints, or inference engines.

![llmcmp comparison scorecard](docs/example-card.png)

- **100% Offline by Default:** Runs locally against Ollama, `llama.cpp`, LM Studio, vLLM, or any OpenAI-compatible endpoint.
- **Web Viewer & Docs:** [llmcmp.shivamramraika.com/docs](https://llmcmp.shivamramraika.com/docs) · Offline browser viewer at [llmcmp.shivamramraika.com/viewer](https://llmcmp.shivamramraika.com/viewer)

## Install

```bash
uvx llmcmp --version
# or install globally
uv tool install llmcmp
# or with pip
pip install llmcmp
```

## 60-Second Quickstart

```bash
# 1. Scaffold starter eval.yaml + schemas.py (or pick a template with --template)
uvx llmcmp init

# 2. Inspect local inference servers (Ollama, llama.cpp, LM Studio, vLLM)
lcmp doctor

# 3. Statically validate YAML, regexes, and schemas.py imports offline
lcmp validate eval.yaml

# 4. Run against a single local model (or filter cases with -k)
lcmp run ollama:llama3.2:3b -k basic-invoice

# 5. Compare baseline vs quantized candidate and export reports + Retina PNG card
lcmp compare ollama:llama3.2:3b-instruct-q8_0 ollama:llama3.2:3b-instruct-q4_K_M \
  --suite examples/quant-bench/eval.yaml \
  -o diff.md -o diff.html -o card.png -o report.json

# 6. Re-render or convert any saved report.json offline
lcmp render report.json -o card.png -o card.svg
```

## Command Cheat Sheet

| Command | Purpose |
| --- | --- |
| `lcmp init [--template <name>] [--list-templates]` | Scaffold `eval.yaml`, `schemas.py`, or CI workflow from 6 templates |
| `lcmp doctor [--suite <path>] [--cloud] [--json]` | Probe local inference servers, credentials, and suite health |
| `lcmp validate [SUITE] [--json]` | Statically check YAML, duplicate IDs, regexes, and `schemas.py` imports |
| `lcmp run <target> [-k <filter>] [-o <file>]` | Run assertions against one model (`--offline` / `--online`) |
| `lcmp compare <base> <cand> [-k <filter>] [--strict]` | Diff pass rates, regressions, TPS, and TTFT between two targets |
| `lcmp render <report.json> [-o <file>]` | Render Rich tables or export `.md`, `.html`, `.svg`, `.png`, `.json` |
| `lcmp auth login \| status \| logout` | Optional llmcmp Cloud authentication (`0o600` credential store) |

## Supported Backends

| Backend | Target Shorthand | Default URL / Env |
| --- | --- | --- |
| `ollama` | `ollama:llama3.2:3b` | `OLLAMA_HOST` / `http://127.0.0.1:11434` |
| `llamacpp` | `llamacpp:qwen@http://127.0.0.1:8080` | `LLAMACPP_URL` / `http://127.0.0.1:8080` |
| `openai` | `openai:local-model` | `OPENAI_BASE_URL` / `http://127.0.0.1:1234/v1` |

See [docs/backends.md](docs/backends.md) for LM Studio, vLLM, and native server timing details.

## Assertions & Exit Codes

- **Assertions:** `json_schema`, `tool_call`, `performance`, `llm_judge`, `contains`, `not_contains`, `regex` — see [docs/assertions.md](docs/assertions.md).
- **Exit codes:** `0` pass/valid · `1` assertion failure or regression (or `--cloud` auth failure in `doctor`) · `2` config, schema, regex, target, or pre-flight error.

## Starter Templates

Scaffold ready-to-run suites for common local AI workflows:

```bash
lcmp init --list-templates
lcmp init my-eval --template json-extraction --offline
```

Available templates: `default`, `json-extraction`, `tool-calling`, `rag-groundedness`, `code-generation`, and `ci-gate` (includes `.github/workflows/llmcmp.yml`).

## Optional Cloud Sync

`llmcmp` is 100% offline by default. To sync sanitized run summaries (`include_outputs: false` strips raw text & tool arguments locally) to [llmcmp.shivamramraika.com](https://llmcmp.shivamramraika.com/):

```yaml
sync:
  mode: offline           # "offline" (default) or "online"
  org: personal           # "personal" or a team org slug
  include_outputs: false  # keeps raw model outputs local
```

Use `lcmp auth login` locally or `LLMCMP_API_KEY` in CI.

## Documentation & Examples

- [Backends Guide](docs/backends.md) — Ollama, `llama.cpp`, LM Studio, vLLM, and OpenAI-compatible setup
- [Assertions Reference](docs/assertions.md) — YAML examples and edge cases for all 7 assertion types
- [CI / GitHub Actions](docs/ci.md) — Gating PRs with `lcmp validate`, `lcmp run`, and `LLMCMP_API_KEY`
- [Starter Examples](docs/examples.md) — All 6 runnable suites in [examples/](examples/) (`quant-bench`, `json-extraction`, `tool-calling`, `rag-groundedness`, `code-generation`, `ci-gate`)
- [Troubleshooting](docs/troubleshooting.md) — Fixing markdown-fenced JSON, `<4096` ctx warnings, and judge VRAM thrashing
- [Security Policy](SECURITY.md) — Offline guarantees, payload stripping, credential permissions, and schema import trust
- [Official Docs](https://llmcmp.shivamramraika.com/docs) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

## Development

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
