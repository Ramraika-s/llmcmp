# json-extraction

Structured JSON extraction suite validating Pydantic v2 contracts (`Invoice`, `SupportTicket`), markdown-fence hygiene, and TPS/TTFT latency thresholds.

## Validate & Run

```bash
lcmp validate examples/json-extraction/eval.yaml
lcmp run ollama:llama3.2:3b --suite examples/json-extraction/eval.yaml
```

Compare two quantizations:

```bash
lcmp compare ollama:llama3.2:3b-instruct-q8_0 ollama:llama3.2:3b-instruct-q4_K_M \
  --suite examples/json-extraction/eval.yaml -o diff.html -o card.png
```
