# ci-gate

Fast 5-case smoke gate covering JSON schema, tool calling, formatting, regex, and latency budget, paired with a ready-to-paste GitHub Actions workflow (`llmcmp-workflow.yml`).

## Validate & Run

```bash
lcmp validate examples/ci-gate/eval.yaml
lcmp run ollama:llama3.2:3b --suite examples/ci-gate/eval.yaml
```
