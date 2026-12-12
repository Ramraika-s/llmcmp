# quant-bench

A 25-case local LLM quantization benchmark (`eval.yaml`) plus a 5-case LLM-as-a-judge suite (`eval_judge.yaml`) designed to surface behavioral regressions between Q8 and Q4 quantizations on 3B–8B models.

## 1. Run on Ollama (Q8 vs Q4)

Pull two quantizations (or any local models you want to compare):

```bash
ollama pull llama3.2:3b-instruct-q8_0
ollama pull llama3.2:3b-instruct-q4_K_M
```

Run the 25-case core benchmark and export Markdown + self-contained HTML reports:

```bash
lcmp compare ollama:llama3.2:3b-instruct-q8_0 ollama:llama3.2:3b-instruct-q4_K_M \
  --suite examples/quant-bench/eval.yaml \
  --out diff.md

lcmp compare ollama:llama3.2:3b-instruct-q8_0 ollama:llama3.2:3b-instruct-q4_K_M \
  --suite examples/quant-bench/eval.yaml \
  --out diff.html
```

## 2. Run on `llama.cpp` (`llama-server`)

Start `llama-server` instances (either on two ports, or sequentially using the same port):

```bash
lcmp compare llamacpp:q8@http://127.0.0.1:8080 llamacpp:q4@http://127.0.0.1:8081 \
  --suite examples/quant-bench/eval.yaml \
  --out diff.html
```

## 3. Run the Judge Suite (`eval_judge.yaml`)

`eval_judge.yaml` defaults to `ollama:llama3.1:8b` as the judge, or you can override it with `--judge`:

```bash
lcmp run ollama:llama3.2:3b-instruct-q4_K_M \
  --suite examples/quant-bench/eval_judge.yaml \
  --judge ollama:llama3.1:8b \
  --out judge-report.html
```
