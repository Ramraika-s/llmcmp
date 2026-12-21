# code-generation

Python function generation suite checking function signature `regex`, stub rejection (`TODO`, `pass`, `NotImplementedError`), and generation throughput (`min_tps`).

## Validate & Run

```bash
lcmp validate examples/code-generation/eval.yaml
lcmp run ollama:qwen2.5-coder:7b --suite examples/code-generation/eval.yaml
```
