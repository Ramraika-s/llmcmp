# Backends Guide

`llmcmp` supports three backend adapters (`ollama`, `llamacpp`, `openai`) sharing a single `httpx.AsyncClient`.

## 1. Ollama

- **Target shorthand:** `ollama:<model>` or `ollama:<model>@http://host:11434`
- **Default URL:** `OLLAMA_HOST` or `http://127.0.0.1:11434`
- **Protocol:** Streaming NDJSON via `POST /api/chat`
- **Native timing extraction:** Extracts `eval_duration`, `eval_count`, `prompt_eval_count`, and `load_duration` directly from the final Ollama frame (`timing_source: "server"`).
- **Pre-flight:** Calls `POST /api/show` to verify the model is pulled, read `quantization_level` / `parameter_size`, and inspect `context_length`.

```bash
lcmp run ollama:llama3.2:3b
lcmp compare ollama:llama3.2:3b-instruct-q8_0 ollama:llama3.2:3b-instruct-q4_K_M
```

## 2. llama.cpp (`llama-server`)

- **Target shorthand:** `llamacpp:<model>@http://127.0.0.1:8080`
- **Default URL:** `LLAMACPP_URL` (or `LLAMACPP_HOST` in `lcmp doctor`) or `http://127.0.0.1:8080`
- **Protocol:** OpenAI-compatible SSE via `POST /v1/chat/completions`
- **Native timing extraction:** Reads llama.cpp's native `timings` object (`predicted_per_second`, `predicted_n`, `predicted_ms`, `prompt_n`, `prompt_ms`) (`timing_source: "server"`).
- **Pre-flight:** Probes `GET /health` (with `/v1/models` fallback) and `GET /props` to read `n_ctx`.

```bash
llama-server -m model-q8.gguf --port 8080 --ctx-size 8192
lcmp run llamacpp:local-q8@http://127.0.0.1:8080
```

## 3. LM Studio, vLLM, and OpenAI-Compatible Endpoints

- **Target shorthand:** `openai:<model>@http://127.0.0.1:1234/v1`
- **Default URL:** `OPENAI_BASE_URL` or `http://127.0.0.1:1234/v1`
- **Auth:** Optional `OPENAI_API_KEY` env var or `api_key:` in `eval.yaml` `targets:`.
- **Protocol:** Streaming SSE via `POST /v1/chat/completions` with `stream_options: {"include_usage": true}`.
- **Timing:** Computes client-side TTFT and TPS (`timing_source: "client"`) using server `usage.completion_tokens` when provided.

```bash
# LM Studio (default port 1234)
lcmp run openai:qwen2.5-7b-instruct@http://127.0.0.1:1234/v1

# vLLM (default port 8000)
lcmp run openai:meta-llama/Llama-3.1-8B-Instruct@http://127.0.0.1:8000/v1
```

## Context-Window Gotchas

- Pre-flight warns whenever a model's configured context window is `< 4096` tokens (`Low context window (<N> tokens) may truncate long prompts or tool definitions`).
- In Ollama, increase context with a Modelfile (`PARAMETER num_ctx 8192`) if tool schemas or RAG prompts are truncated.
- In `llama-server`, pass `--ctx-size 8192` (or higher) when starting the server.
