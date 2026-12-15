# llmcmp

**Pytest for Local AI** — fast regression testing and quantization diffing (`llmcmp` / `lcmp`) for local LLMs.

Catch JSON schema drift, broken tool calling, instruction regressions, and TPS/TTFT latency changes when moving between quantizations (e.g. `Q8_0` vs `Q4_K_M`), model updates, or inference engines.

- **Web Viewer & Cloud Sync:** [https://llmcmp.shivamramraika.com/](https://llmcmp.shivamramraika.com/) (offline browser viewer at `/viewer`, team dashboards & shareable runs via `lcmp auth login`).

## Install

```bash
uvx llmcmp --version
# or install globally
uv tool install llmcmp
# or with pip
pip install llmcmp
```

## 30-Second Quickstart

```bash
# 1. Scaffold starter eval.yaml + schemas.py
lcmp init

# 2. Run against a single local model (with automatic pre-flight server & model checks)
lcmp run ollama:llama3.2:3b

# 3. Compare baseline vs quantized candidate and export multiple report formats at once
lcmp compare ollama:llama3.2:3b-instruct-q8_0 ollama:llama3.2:3b-instruct-q4_K_M \
  -o diff.md -o diff.html -o card.png -o report.json

# 4. Re-render or convert a saved JSON report offline (no inference server required)
lcmp render report.json
lcmp render report.json -o card.png -o card.svg
```

Pass `--no-preflight` on `lcmp run` or `lcmp compare` to skip pre-flight server health and model availability probes.

### Example Comparison Output

```text
╭────────────────────────────── llmcmp compare ───────────────────────────────╮
│ Suite: quant-bench-core  |  Runs/case: 1                                       │
│ Baseline: ollama-q8 (100.0%)  →  Candidate: ollama-q4 (88.0%)                  │
│ Regressions: 3  |  Improvements: 0  |  TPS Δ: +38.4%  |  TTFT Δ: -22 ms        │
╰────────────────────────────────────────────────────────────────────────────────╯
┏━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━┓
┃ Case    ┃ Baseline ┃ Candidate ┃ Diff   ┃ TPS (tok/s) ┃  TPS Δ ┃ TTFT Δ ┃
┡━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━┩
│ json-01 │ PASS     │ PASS      │ = PASS │ 42.1 → 58.3 │ +38.5% │ -18 ms │
│ json-05 │ PASS     │ FAIL      │ ▼ REGR │ 41.8 → 57.9 │ +38.5% │ -25 ms │
│ tool-02 │ PASS     │ PASS      │ = PASS │ 43.0 → 59.1 │ +37.4% │ -21 ms │
└─────────┴──────────┴───────────┴────────┴─────────────┴────────┴────────┘
```

## Supported Backends

| Backend | Target Shorthand | Default URL / Env | Native Server Metrics |
| --- | --- | --- | --- |
| `ollama` | `ollama:llama3.2:3b` | `OLLAMA_HOST` / `http://127.0.0.1:11434` | `eval_duration`, `load_duration` |
| `llamacpp` | `llamacpp:qwen@http://127.0.0.1:8080` | `LLAMACPP_URL` / `http://127.0.0.1:8080` | `predicted_per_second`, `prompt_ms` |
| `openai` | `openai:local-model` | `OPENAI_BASE_URL` / `http://127.0.0.1:1234/v1` | Client TTFT & TPS + `usage` |

## Assertions

| Type | Purpose |
| --- | --- |
| `json_schema` | Validate JSON syntax and Pydantic `schemas.py:Model` contracts |
| `tool_call` | Verify tool name, nested arguments (`exact_arguments`), and `forbid_other_calls` |
| `performance` | Gate `min_tps`, `max_ttft_ms`, and `max_total_ms` |
| `contains` | Assert required substrings (`match_all`, `case_sensitive`) |
| `not_contains` | Reject markdown fences, apologies, or banned phrases |
| `regex` | Regular expression matching (`ignorecase`, `multiline`, `dotall`, `negate`) |
| `llm_judge` | Local LLM-as-a-judge rubric scoring with two-phase VRAM-friendly execution |

## Report Formats & Exit Codes

- **Exports (repeatable `-o` / `--out`):**
  - Rich terminal tables (stdout, or via `lcmp render report.json`)
  - GitHub-flavored Markdown (`.md`, default)
  - Self-contained HTML5 (`.html` / `.htm`)
  - Social-ready dark-slate vector scorecards (`.svg`)
  - 2x Retina 1600px PNG scorecards (`.png`, powered by `Pillow`)
  - Structured JSON (`.json`, compatible with offline `lcmp render`)
- **Exit Codes:**
  - `0` — All assertions passed (or zero regressions in `compare`, or valid `render`)
  - `1` — Assertion failure in `run`, or regression in `compare` (or any candidate failure with `--strict`)
  - `2` — Configuration, target, schema, pre-flight, or report JSON validation error

## Cloud Sync & Authentication (Optional)

`llmcmp` runs 100% offline by default. When you want hosted run history, team organization workspaces, or shareable report links at [https://llmcmp.shivamramraika.com/](https://llmcmp.shivamramraika.com/), authenticate with `lcmp auth login`:

```bash
# Authenticate via browser (GitHub / Google / Email), terminal password, or API token
lcmp auth login
lcmp auth status
lcmp auth logout
```

Configure defaults in `eval.yaml` or override per invocation on `lcmp run` / `lcmp compare`:

```yaml
sync:
  mode: offline           # "offline" (default) or "online"
  org: personal           # "personal" or a team org slug
  include_outputs: false  # strips raw model text & tool arguments when false
```

- `--offline` / `--online` — override `sync.mode` for a single run
- `--org <slug>` / `--project <slug>` — target organization and project
- `--with-outputs` / `--no-outputs` — include or strip raw model text and tool-call arguments during sync
- CI environments can pass `LLMCMP_API_KEY=lcmp_live_...` instead of a local credentials file.

## Benchmark Suite (`examples/quant-bench`)

Try the 25-case quantization benchmark in [examples/quant-bench/](examples/quant-bench/README.md):

```bash
lcmp compare ollama:llama3.2:3b-instruct-q8_0 ollama:llama3.2:3b-instruct-q4_K_M \
  --suite examples/quant-bench/eval.yaml \
  -o diff.html -o card.png -o report.json
```

## Development

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

## Contributing

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, architecture notes, extension guides, and the PR verification checklist. All contributions are licensed under the Apache License 2.0.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
