# Security Policy

## Offline-by-Default Guarantee

`llmcmp` executes **100% locally and offline by default**:

- `lcmp run`, `lcmp compare`, `lcmp validate`, `lcmp render`, and `lcmp doctor` make **zero external network calls** unless you explicitly opt in (`--online`, `sync.mode: online`, `lcmp auth login`, or `lcmp doctor --cloud`).
- All prompts, model outputs, and tool arguments remain on your machine when running in offline mode.

## Cloud Sync Payload Sanitization (`include_outputs: false`)

When online sync is enabled (`--online` or `sync.mode: online`), `llmcmp` defaults to `include_outputs: false`. Before any HTTP request leaves your machine, `sanitize_report_for_sync` strips:

- Raw model text (`result.content = ""`)
- Raw tool-call payloads (`result.tool_calls = []`)

Only case IDs, pass/fail outcomes, and latency/throughput metrics are uploaded unless you explicitly pass `--with-outputs` or set `include_outputs: true` in `eval.yaml`.

## Credential Storage & CI Hygiene

- Interactive `lcmp auth login` stores your token in `~/.config/llmcmp/credentials.json` (or `$XDG_CONFIG_HOME/llmcmp/credentials.json` / `$LLMCMP_CONFIG_DIR/credentials.json`).
- On POSIX systems, the directory is created with `0o700` and `credentials.json` is written with owner-only `0o600` permissions. Run `lcmp doctor` to verify file permissions.
- In CI/CD, prefer `LLMCMP_API_KEY` stored as an encrypted repository secret rather than committing credentials files.

## Dynamic `schemas.py` Import Trust Warning

`json_schema` assertions dynamically import Python modules (e.g., `schemas.py:Invoice`) via `importlib` during `lcmp validate`, `lcmp run`, and `lcmp compare`. Importing a Python file executes top-level module code.

**Only run or validate `eval.yaml` suites and `schemas.py` files from trusted sources.** Inspect untrusted `schemas.py` files before executing `lcmp validate`, `lcmp run`, or `lcmp compare`.

## Reporting a Vulnerability

If you discover a security vulnerability in `llmcmp`:

1. **Do not** open a public GitHub issue with exploit details.
2. Report it privately via [GitHub Security Advisories](https://github.com/Ramraika-s/llmcmp/security/advisories/new) on `Ramraika-s/llmcmp`.
3. Include reproduction steps, affected `llmcmp` version (`lcmp --version`), and potential impact. We will acknowledge receipt and coordinate a fix before public disclosure.
