# Changelog

All notable changes to `quantdiff` are documented in this file.

## [0.2.0] - 2026-12-11

### Added
- Self-contained HTML5 report exporters (`export_suite_html`, `export_comparison_html`) with light/dark CSS, semantic badges, expandable failure `<details>`, and strict HTML escaping.
- `.html` / `.htm` output routing in `qd run --out` and `qd compare --out`.
- 25-case `examples/quant-bench/eval.yaml` benchmark suite, 5-case `examples/quant-bench/eval_judge.yaml` suite, and `examples/quant-bench/schemas.py`.
- PyPI keywords and classifiers in `pyproject.toml`.

## [0.1.1] - 2026-12-08

### Added
- `tool_call` assertion evaluator with recursive subset/exact argument matching, strict bool-vs-int distinction, `forbid_other_calls`, and malformed argument handling.
- Async `llm_judge` assertion evaluator with resilient JSON verdict parsing and `--judge` CLI option + pre-flight check.
- Two-phase VRAM-friendly judge execution in `runner.py` so all target inferences finish before loading the judge model.

## [0.1.0] - 2026-12-03

### Added
- Installable `quantdiff` / `qd` Typer CLI with `init`, `run`, and `compare` commands.
- Rich terminal tables, GitHub-flavored Markdown exporters, and JSON report serialization.
- Semaphore-bounded async runner with warmup pass and deterministic comparison diff engine.
- Streaming SSE/NDJSON backends (`ollama`, `llamacpp`, `openai`) sharing a single `httpx.AsyncClient`.
- Core deterministic and performance assertions (`contains`, `not_contains`, `regex`, `json_schema`, `performance`).
