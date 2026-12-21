# Troubleshooting

## 1. Model Wraps JSON in Markdown Fences (```` ```json ... ``` ````)

- **Symptom:** `json_schema` fails with `Invalid JSON: Expecting value`.
- **Fix:** Either strengthen your prompt (`Return ONLY raw JSON with no markdown fences`) and keep `not_contains: ["```"]`, or set `strip_markdown_fences: true` on the `json_schema` assertion.

## 2. Stringified or Wrongly Typed Tool Arguments

- **Symptom:** `tool_call` fails because `"order_id": "9012"` (string) was returned instead of `9012` (integer), or `true` vs `1`.
- **Fix:** Ensure your tool parameter JSON schema specifies `"type": "integer"` or `"type": "boolean"`. Smaller quantizations (e.g. `Q4_K_M`) frequently regress on strict argument types; use `lcmp compare` to catch this before shipping.

## 3. Low Context Window (`< 4096` Tokens) Pre-flight Warning

- **Symptom:** Pre-flight prints `Low context window (2048 tokens) may truncate long prompts or tool definitions.`
- **Fix:** Increase `num_ctx` in Ollama (e.g., `PARAMETER num_ctx 8192` in Modelfile) or pass `--ctx-size 8192` to `llama-server`.

## 4. VRAM Thrashing with `llm_judge`

- **Symptom:** Slow runs when `target` and `judge` are two large local models on one GPU.
- **Behavior:** `llmcmp` automatically uses two-phase execution when `judge_target != target` — all candidate inferences finish before the judge model is loaded.
- **Tip:** Keep `--concurrency 1` (the default) on single-GPU machines so models do not fight for VRAM.

## 5. `llama-server` Connection Errors or `loading` Status

- **Symptom:** `lcmp doctor` or pre-flight reports `Cannot reach http://127.0.0.1:8080` or `http_503`.
- **Fix:** Verify `llama-server` is running and listening on the expected host/port (`LLAMACPP_URL=http://127.0.0.1:8080`). HTTP `503` usually means the model is still loading into memory; wait a few seconds and re-run `lcmp doctor`.
