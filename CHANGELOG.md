# Changelog

All notable changes to `llmcmp` are documented in this file.

## [0.5.0] - 2026-12-21

### Added
- Case filtering (`-k` / `--filter`) on `lcmp run` and `lcmp compare` via `filter_suite_cases` in `src/llmcmp/loader.py` (supports repeatable and comma-separated terms, case-insensitive substring matching, and clear `ValueError` when zero cases match).
- Static offline suite validator (`src/llmcmp/validator.py` and `lcmp validate [SUITE] [--json]`) checking YAML syntax, strict `EvalSuite` schema, duplicate case IDs, `schemas.py:Model` resolution, `regex` compilation, and non-fatal warnings.
- Local environment & inference server diagnostics (`src/llmcmp/doctor.py` and `lcmp doctor [--cloud] [--suite] [--json]`) probing Ollama, `llama.cpp`, LM Studio, and vLLM concurrently, checking `0o600` credentials hygiene, and optionally verifying cloud auth with `--cloud`.
- Built-in starter templates (`src/llmcmp/templates.py`) with `lcmp init --template` and `lcmp init --list-templates` (`default`, `json-extraction`, `tool-calling`, `rag-groundedness`, `code-generation`, `ci-gate`).
- Five new runnable example suites under `examples/` (`json-extraction`, `tool-calling`, `rag-groundedness`, `code-generation`, `ci-gate`).
- Richer `Examples:` help blocks across CLI commands, `SECURITY.md`, `docs/example-card.png`, and guides in `docs/` (`backends.md`, `assertions.md`, `ci.md`, `examples.md`, `troubleshooting.md`).

## [0.4.0] - 2026-12-15

### Added
- `SyncConfig` (`sync:` block in `eval.yaml`) and `EvalSuite.sync` in `src/llmcmp/models.py` (strictly offline by default).
- Credential store (`0o600` on POSIX, `LLMCMP_API_KEY` and `LLMCMP_CONFIG_DIR` support) and browser/password/token authentication flows in `src/llmcmp/auth.py`.
- `lcmp auth login`, `lcmp auth status` (`whoami`), and `lcmp auth logout` CLI commands.
- Privacy-preserving report sanitization (`sanitize_report_for_sync` stripping raw outputs unless `include_outputs=True`) and `upload_run` in `src/llmcmp/sync.py`.
- `--offline`, `--online`, `--org`, `--project`, `--with-outputs`, and `--no-outputs` flags on `lcmp run` and `lcmp compare`, plus interactive sync mode selection in `lcmp init`.
- Website links (`https://llmcmp.shivamramraika.com/` and `/viewer`) in `pyproject.toml`, CLI `--help`, `lcmp init`, and run footers.

## [0.3.0] - 2026-12-15

### Changed
- Renamed package and CLI from `quantdiff` (`qd`) to `llmcmp` (`lcmp`).
- Added `[project.urls]` PyPI metadata (`Homepage`, `Repository`, `Issues`, `Changelog`) and `"pillow>=10.1,<12.0"` dependency in `pyproject.toml`.

### Added
- Fast pre-flight server health and model availability checks (`src/llmcmp/preflight.py`) wired into `lcmp run` and `lcmp compare` (with `--no-preflight` opt-out).
- Social-ready dark-slate `.svg` and 2x Retina 1600px `.png` scorecard exporters (`src/llmcmp/card.py`) wired into `--out` / `-o`.
- Offline `lcmp render <report.json>` command to render Rich terminal tables or export `.md`, `.html`, `.svg`, `.png`, and `.json` without contacting any inference server.
- PyPI Trusted Publishing release workflow (`.github/workflows/release.yml`) with tag-to-version verification.

## [0.2.1] - 2026-12-12

### Fixed
- Read streamed HTTP error responses (`status_code >= 400`) inside the stream context before closing and extract Ollama/OpenAI JSON error messages cleanly in `format_http_status_error`.
- Prevented vertical cell wrapping and case ID clipping in `render_comparison_report` at 80-column widths (`no_wrap=True`, compact `= PASS` / `= FAIL` / `▼ REGR` / `▲ IMPR` labels, and `TPS (tok/s)` `10.0 → 15.9` formatting).
- Styled `0 reg` with `badge-pass` and `0 imp` with `badge-neutral` in `export_comparison_html`.
- Made `--out` / `-o` repeatable on `lcmp run` and `lcmp compare` so multiple output formats can be exported in a single run.

## [0.2.0] - 2026-12-11

### Added
- Self-contained HTML5 report exporters (`export_suite_html`, `export_comparison_html`) with light/dark CSS, semantic badges, expandable failure `<details>`, and strict HTML escaping.
- `.html` / `.htm` output routing in `lcmp run --out` and `lcmp compare --out`.
- 25-case `examples/quant-bench/eval.yaml` benchmark suite, 5-case `examples/quant-bench/eval_judge.yaml` suite, and `examples/quant-bench/schemas.py`.
- PyPI keywords and classifiers in `pyproject.toml`.

## [0.1.1] - 2026-12-08

### Added
- `tool_call` assertion evaluator with recursive subset/exact argument matching, strict bool-vs-int distinction, `forbid_other_calls`, and malformed argument handling.
- Async `llm_judge` assertion evaluator with resilient JSON verdict parsing and `--judge` CLI option + pre-flight check.
- Two-phase VRAM-friendly judge execution in `runner.py` so all target inferences finish before loading the judge model.

## [0.1.0] - 2026-12-03

### Added
- Installable `llmcmp` / `lcmp` Typer CLI with `init`, `run`, and `compare` commands.
- Rich terminal tables, GitHub-flavored Markdown exporters, and JSON report serialization.
- Semaphore-bounded async runner with warmup pass and deterministic comparison diff engine.
- Streaming SSE/NDJSON backends (`ollama`, `llamacpp`, `openai`) sharing a single `httpx.AsyncClient`.
- Core deterministic and performance assertions (`contains`, `not_contains`, `regex`, `json_schema`, `performance`).
