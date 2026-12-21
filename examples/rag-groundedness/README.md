# rag-groundedness

RAG groundedness and abstention suite combining deterministic citation `regex` / `contains` / `not_contains` checks with local two-phase `llm_judge` scoring.

## Validate & Run

```bash
lcmp validate examples/rag-groundedness/eval.yaml
lcmp run ollama:llama3.2:3b --suite examples/rag-groundedness/eval.yaml --judge ollama:llama3.1:8b
```
