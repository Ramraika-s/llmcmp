# tool-calling

Multi-tool routing suite testing strict typed arguments (`exact_arguments: true`, `forbid_other_calls: true`) and a negative no-tool-call check.

## Validate & Run

```bash
lcmp validate examples/tool-calling/eval.yaml
lcmp run ollama:llama3.2:3b --suite examples/tool-calling/eval.yaml
```
