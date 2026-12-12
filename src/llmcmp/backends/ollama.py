"""Ollama `/api/chat` NDJSON streaming inference backend."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from llmcmp.backends.base import (
    BackendRequest,
    build_messages,
    build_openai_tools,
    compute_client_tps,
    format_http_status_error,
    make_error_result,
    make_warmup_request,
    parse_tool_arguments,
    resolve_system_prompt,
)
from llmcmp.models import ModelTarget, RunResult, RunTimings, ToolCall


class OllamaBackend:
    """Streaming NDJSON adapter for Ollama's `/api/chat` endpoint."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    async def warmup(self, target: ModelTarget, timeout_s: float = 60.0) -> RunResult:
        """Send a 1-token warmup request to load weights before timed cases."""
        return await self.generate(target, make_warmup_request(timeout_s))

    def _build_payload(self, target: ModelTarget, request: BackendRequest) -> dict[str, Any]:
        """Construct the JSON request body for Ollama `/api/chat`."""
        system_prompt = resolve_system_prompt(request)
        options: dict[str, Any] = {"temperature": request.params.temperature}
        if request.params.max_tokens is not None:
            options["num_predict"] = request.params.max_tokens
        if request.params.top_p is not None:
            options["top_p"] = request.params.top_p
        if request.params.seed is not None:
            options["seed"] = request.params.seed

        payload: dict[str, Any] = {
            "model": target.model,
            "messages": build_messages(request.prompt, system_prompt),
            "stream": True,
            "options": options,
        }
        if request.tools:
            payload["tools"] = build_openai_tools(request.tools)
        return payload

    async def generate(self, target: ModelTarget, request: BackendRequest) -> RunResult:
        """Execute a streaming Ollama `/api/chat` call and return normalized RunResult."""
        url = f"{target.base_url.strip().rstrip('/')}/api/chat"
        payload = self._build_payload(target, request)

        t_start = time.perf_counter()
        t_first_token: float | None = None
        content_parts: list[str] = []
        content_chunk_count = 0
        tool_calls: list[ToolCall] = []
        finish_reason: str | None = None
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        load_duration_ms: float | None = None
        server_tps: float | None = None

        try:
            async with self._client.stream(
                "POST",
                url,
                json=payload,
                timeout=request.params.timeout_s,
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                response.raise_for_status()
                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line:
                        continue

                    chunk = json.loads(line)
                    if not isinstance(chunk, dict):
                        continue

                    message = chunk.get("message")
                    if isinstance(message, dict):
                        content_piece = message.get("content")
                        thinking_piece = message.get("thinking")
                        msg_tools = message.get("tool_calls")

                        has_token_activity = (
                            bool(content_piece) or bool(thinking_piece) or bool(msg_tools)
                        )
                        if has_token_activity and t_first_token is None:
                            t_first_token = time.perf_counter()

                        if isinstance(content_piece, str) and content_piece:
                            content_parts.append(content_piece)
                            content_chunk_count += 1

                        if isinstance(msg_tools, list):
                            _collect_ollama_tool_calls(tool_calls, msg_tools)

                    if chunk.get("done") is True:
                        if chunk.get("done_reason") is not None:
                            finish_reason = str(chunk["done_reason"])
                        if isinstance(chunk.get("prompt_eval_count"), int):
                            prompt_tokens = chunk["prompt_eval_count"]
                        if isinstance(chunk.get("eval_count"), int):
                            completion_tokens = chunk["eval_count"]

                        load_ns = chunk.get("load_duration")
                        if isinstance(load_ns, int | float) and load_ns >= 0:
                            load_duration_ms = float(load_ns) / 1_000_000.0

                        eval_ns = chunk.get("eval_duration")
                        if (
                            isinstance(completion_tokens, int)
                            and completion_tokens > 0
                            and isinstance(eval_ns, int | float)
                            and eval_ns > 0
                        ):
                            server_tps = completion_tokens / (float(eval_ns) / 1_000_000_000.0)
                        break

        except httpx.HTTPStatusError as exc:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return make_error_result(await format_http_status_error(exc), total_ms)
        except httpx.RequestError as exc:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return make_error_result(f"{type(exc).__name__}: {exc}", total_ms)
        except json.JSONDecodeError as exc:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return make_error_result(f"Invalid NDJSON payload: {exc.msg}", total_ms)

        t_end = time.perf_counter()
        total_ms = max(0.0, (t_end - t_start) * 1000.0)
        ttft_ms = (
            max(0.0, (t_first_token - t_start) * 1000.0) if t_first_token is not None else None
        )

        effective_completion_tokens = (
            completion_tokens
            if completion_tokens is not None
            else (content_chunk_count if content_chunk_count > 0 else None)
        )
        generation_ms = (
            (total_ms - ttft_ms) if (ttft_ms is not None and ttft_ms < total_ms) else total_ms
        )
        tokens_per_sec = (
            server_tps
            if server_tps is not None
            else compute_client_tps(effective_completion_tokens, generation_ms)
        )

        return RunResult(
            content="".join(content_parts),
            tool_calls=tool_calls,
            timings=RunTimings(
                ttft_ms=ttft_ms,
                total_ms=total_ms,
                tokens_per_sec=tokens_per_sec,
                prompt_tokens=prompt_tokens,
                completion_tokens=effective_completion_tokens,
                load_duration_ms=load_duration_ms,
                timing_source="server" if server_tps is not None else "client",
            ),
            finish_reason=finish_reason,
        )


def _collect_ollama_tool_calls(target_list: list[ToolCall], raw_calls: list[Any]) -> None:
    """Parse Ollama `message.tool_calls` entries into ToolCall contracts."""
    for entry in raw_calls:
        if not isinstance(entry, dict):
            continue
        func = entry.get("function")
        if not isinstance(func, dict):
            continue
        raw_name = func.get("name")
        name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else "unknown"
        raw_args = func.get("arguments", {})
        args, raw_str, parse_error = parse_tool_arguments(raw_args)
        target_list.append(
            ToolCall(
                name=name,
                arguments=args,
                raw_arguments=raw_str,
                parse_error=parse_error,
            )
        )


__all__ = ["OllamaBackend"]
