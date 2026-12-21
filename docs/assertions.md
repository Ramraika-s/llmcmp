# Assertions Reference

Every test case in `eval.yaml` requires at least one entry in `assertions:`.

## 1. `json_schema`

Validates that the response is valid JSON and optionally conforms to a Pydantic `BaseModel` subclass.

```yaml
assertions:
  - type: json_schema
    schema: schemas.py:Invoice
    strip_markdown_fences: false   # set true to unwrap ```json ... ``` fences
```

Omit `schema:` to check only that the output parses as valid JSON.

## 2. `tool_call`

Verifies that the model invoked the expected function with matching arguments.

```yaml
assertions:
  - type: tool_call
    name: run_sql
    arguments:
      table: orders
      order_id: 9012
    exact_arguments: true      # false (default) checks subset; true checks exact keys
    forbid_other_calls: true   # fail if any extra/other tool was also called
```

Note: `tool_call` distinguishes `bool` from `int` (`True` will not match `1`).

## 3. `performance`

Gates throughput and latency using server-native metrics (when available) or client measurements. At least one threshold is required.

```yaml
assertions:
  - type: performance
    min_tps: 30.0
    max_ttft_ms: 500
    max_total_ms: 5000
```

## 4. `llm_judge`

Grades responses against a rubric using a local or remote judge model (`0.0` to `1.0`).

```yaml
judge:
  target: "ollama:llama3.1:8b"
  temperature: 0.0

cases:
  - id: rag-check
    prompt: "Summarize the SLA uptime."
    assertions:
      - type: llm_judge
        rubric: "States 99.95% uptime accurately without hallucinating."
        min_score: 0.8
```

`llmcmp` executes `llm_judge` in two phases when `judge_target != target` so all candidate inferences complete before loading the judge model into VRAM.

## 5. `contains`

Checks that expected substring(s) appear in the response text.

```yaml
assertions:
  - type: contains
    values: ["SELECT", "users"]
    match_all: true         # false = pass if any value matches
    case_sensitive: false
```

## 6. `not_contains`

Fails if any forbidden substring appears in the response text.

```yaml
assertions:
  - type: not_contains
    values: ["```", "Here is", "As an AI"]
    case_sensitive: true
```

## 7. `regex`

Matches (or rejects when `negate: true`) a Python regular expression.

```yaml
assertions:
  - type: regex
    pattern: "^\\s*\\d+\\.\\d+\\.\\d+\\s*$"
    flags: [ignorecase]   # allowed: ignorecase, multiline, dotall
    negate: false
```
