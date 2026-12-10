# quantdiff

**Pytest for Local AI** — fast regression testing and quantization diffing (`quantdiff` / `qd`) for local LLMs.

Catch JSON schema drift, broken tool calling, instruction regressions, and TPS/TTFT latency changes when moving between quantizations (e.g. `Q8_0` vs `Q4_K_M`), model updates, or inference engines.

## Install

```bash
uvx quantdiff --version
# or install globally
uv tool install quantdiff
# or with pip
pip install quantdiff
```

## 30-Second Quickstart

```bash
# 1. Scaffold starter eval.yaml + schemas.py
qd init

# 2. Run against a single local model
qd run ollama:llama3.2:3b

# 3. Compare baseline vs quantized candidate and export a standalone HTML report
qd compare ollama:llama3.2:3b-instruct-q8_0 ollama:llama3.2:3b-instruct-q4_K_M --out diff.html
```

### Example Comparison Output

```text
╭────────────────────────────── quantdiff compare ───────────────────────────────╮
│ Suite: quant-bench-core  |  Runs/case: 1                                       │
│ Baseline: ollama-q8 (100.0%)  →  Candidate: ollama-q4 (88.0%)                  │
│ Regressions: 3  |  Improvements: 0  |  TPS Δ: +38.4%  |  TTFT Δ: -22 ms        │
╰────────────────────────────────────────────────────────────────────────────────╯
┏━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━┓
┃ Case    ┃ Baseline ┃ Candidate ┃ Diff           ┃       TPS (Base -> Cand) ┃  TPS Δ ┃ TTFT Δ ┃
┡━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━┩
│ json-01 │ PASS     │ PASS      │ UNCHANGED_PASS │ 42.1 tok/s -> 58.3 tok/s │ +38.5% │ -18 ms │
│ json-05 │ PASS     │ FAIL      │ REGRESSION     │ 41.8 tok/s -> 57.9 tok/s │ +38.5% │ -25 ms │
│ tool-02 │ PASS     │ PASS      │ UNCHANGED_PASS │ 43.0 tok/s -> 59.1 tok/s │ +37.4% │ -21 ms │
└─────────┴──────────┴───────────┴────────────────┴──────────────────────────┴────────┴────────┘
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

- **Exports:** Rich terminal tables (stdout), GitHub-flavored Markdown (`.md`), self-contained HTML5 (`.html` / `.htm`), and structured JSON (`.json`).
- **Exit Codes:**
  - `0` — All assertions passed (or zero regressions in `compare`)
  - `1` — Assertion failure in `run`, or regression in `compare` (or any candidate failure with `--strict`)
  - `2` — Configuration, target, schema, or pre-flight validation error

## Benchmark Suite (`examples/quant-bench`)

Try the 25-case quantization benchmark in [examples/quant-bench/](examples/quant-bench/README.md):

```bash
qd compare ollama:llama3.2:3b-instruct-q8_0 ollama:llama3.2:3b-instruct-q4_K_M \
  --suite examples/quant-bench/eval.yaml \
  --out diff.html
```

## Development

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
