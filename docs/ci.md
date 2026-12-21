# CI / GitHub Actions Guide

Use `llmcmp` in CI to validate suites on every pull request and gate model/prompt changes on deterministic regressions.

## Exit Codes

| Exit Code | Meaning |
| --- | --- |
| `0` | All assertions passed (`run`), zero regressions (`compare`), or suite is valid (`validate`) |
| `1` | Assertion failure (`run`), regression (`compare`, or any candidate failure with `--strict`), or `--cloud` auth failure (`doctor`) |
| `2` | Invalid YAML/schema/regex, missing `schemas.py` symbol, zero `-k` filter matches, invalid target, or pre-flight failure |

## Pre-Commit & Offline Validation

Run `lcmp validate` in CI even when no GPU runner is available:

```bash
uvx llmcmp validate eval.yaml
```

## GitHub Actions Workflow

Scaffold a ready-to-use smoke suite and workflow with:

```bash
lcmp init --template ci-gate --offline
```

Example `.github/workflows/llmcmp.yml`:

```yaml
name: llmcmp Eval Gate

on:
  pull_request:
  workflow_dispatch:

jobs:
  eval-gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v5

      - name: Validate eval suite offline
        run: uvx llmcmp validate eval.yaml

      - name: Run llmcmp smoke gate
        env:
          LLMCMP_API_KEY: ${{ secrets.LLMCMP_API_KEY }}
        run: |
          uvx llmcmp run openai:local-model@http://127.0.0.1:8000/v1 \
            --suite eval.yaml \
            --offline \
            -o report.md -o report.json
```

## `--offline` vs `--online` & `LLMCMP_API_KEY`

- Pass `--offline` (default) to keep all evaluation data on the runner.
- Pass `--online` with `LLMCMP_API_KEY` set as a GitHub Actions secret to upload sanitized run summaries (`include_outputs: false` by default).
- Pass `-k <case_id>` to run a fast targeted subset on PRs.
