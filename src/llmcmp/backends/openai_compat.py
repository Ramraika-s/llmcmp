"""OpenAI-compatible SSE streaming inference backend."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from llmcmp.backends.base import (
    BackendRequest,
    build_chat_completions_url,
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


class OpenAICompatBackend:
    """Streaming SSE adapter for OpenAI-compatible `/v1/chat/completions` APIs."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    async def warmup(self, target: ModelTarget, timeout_s: float = 60.0) -> RunResult:
        """Send a 1-token warmup request to load weights before timed cases."""
        return await self.generate(target, make_warmup_request(timeout_s))

    def _build_payload(self, target: ModelTarget, request: BackendRequest) -> dict[str, Any]:
        """Construct the JSON request body for `/v1/chat/completions`."""
        system_prompt = resolve_system_prompt(request)
        payload: dict[str, Any] = {
            "model": target.model,
            "messages": build_messages(request.prompt, system_prompt),
            "temperature": request.params.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if request.params.max_tokens is not None:
            payload["max_tokens"] = request.params.max_tokens
        if request.params.top_p is not None:
            payload["top_p"] = request.params.top_p
        if request.params.seed is not None:
            payload["seed"] = request.params.seed
        if request.tools:
            payload["tools"] = build_openai_tools(request.tools)
        return payload

    def _extract_server_timings(
        self,
        last_chunk: dict[str, Any] | None,
        raw_timings: dict[str, Any] | None,
        client_timings: RunTimings,
    ) -> RunTimings:
        """Hook for subclasses (e.g. llama.cpp) to overlay native server timings."""
        return client_timings

    async def generate(self, target: ModelTarget, request: BackendRequest) -> RunResult:
        """Execute a streaming chat completion request and return normalized RunResult."""
        url = build_chat_completions_url(target.base_url)
        payload = self._build_payload(target, request)
        headers: dict[str, str] = {"Accept": "text/event-stream"}
        if target.api_key:
            headers["Authorization"] = f"Bearer {target.api_key}"

        t_start = time.perf_counter()
        t_first_token: float | None = None
        content_parts: list[str] = []
        content_chunk_count = 0
        tool_buffers: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        last_chunk: dict[str, Any] | None = None
        raw_timings: dict[str, Any] | None = None

        try:
            async with self._client.stream(
                "POST",
                url,
                json=payload,
                headers=headers,
                timeout=request.params.timeout_s,
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                response.raise_for_status()
                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue

                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break

                    chunk = json.loads(data_str)
                    if not isinstance(chunk, dict):
                        continue
                    last_chunk = chunk

                    chunk_timings = chunk.get("timings")
                    if isinstance(chunk_timings, dict):
                        raw_timings = chunk_timings

                    usage = chunk.get("usage")
                    if isinstance(usage, dict):
                        if isinstance(usage.get("prompt_tokens"), int):
                            prompt_tokens = usage["prompt_tokens"]
                        if isinstance(usage.get("completion_tokens"), int):
                            completion_tokens = usage["completion_tokens"]

                    choices = chunk.get("choices")
                    if not isinstance(choices, list) or not choices:
                        continue
                    choice = choices[0]
                    if not isinstance(choice, dict):
                        continue

                    if choice.get("finish_reason") is not None:
                        finish_reason = str(choice["finish_reason"])

                    delta = choice.get("delta")
                    if not isinstance(delta, dict):
                        continue

                    text_piece = delta.get("content")
                    reasoning_piece = delta.get("reasoning_content")
                    delta_tools = delta.get("tool_calls")

                    has_token_activity = (
                        bool(text_piece) or bool(reasoning_piece) or bool(delta_tools)
                    )
                    if has_token_activity and t_first_token is None:
                        t_first_token = time.perf_counter()

                    if isinstance(text_piece, str) and text_piece:
                        content_parts.append(text_piece)
                        content_chunk_count += 1

                    if isinstance(delta_tools, list):
                        _accumulate_tool_fragments(tool_buffers, delta_tools)

        except httpx.HTTPStatusError as exc:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return make_error_result(await format_http_status_error(exc), total_ms)
        except httpx.RequestError as exc:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return make_error_result(f"{type(exc).__name__}: {exc}", total_ms)
        except json.JSONDecodeError as exc:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return make_error_result(f"Invalid SSE JSON payload: {exc.msg}", total_ms)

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
        tokens_per_sec = compute_client_tps(effective_completion_tokens, generation_ms)

        client_timings = RunTimings(
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            tokens_per_sec=tokens_per_sec,
            prompt_tokens=prompt_tokens,
            completion_tokens=effective_completion_tokens,
            timing_source="client",
        )
        final_timings = self._extract_server_timings(last_chunk, raw_timings, client_timings)
        tool_calls = _finalize_tool_calls(tool_buffers)

        return RunResult(
            content="".join(content_parts),
            tool_calls=tool_calls,
            timings=final_timings,
            finish_reason=finish_reason,
        )


def _accumulate_tool_fragments(
    buffers: dict[int, dict[str, str]],
    delta_tools: list[Any],
) -> None:
    """Merge streamed OpenAI tool call delta fragments keyed by tool index."""
    for entry in delta_tools:
        if not isinstance(entry, dict):
            continue
        idx = entry.get("index", 0)
        if not isinstance(idx, int):
            idx = 0
        slot = buffers.setdefault(idx, {"name": "", "arguments": ""})
        func = entry.get("function")
        if isinstance(func, dict):
            name_part = func.get("name")
            if isinstance(name_part, str):
                slot["name"] += name_part
            args_part = func.get("arguments")
            if isinstance(args_part, str):
                slot["arguments"] += args_part


def _finalize_tool_calls(buffers: dict[int, dict[str, str]]) -> list[ToolCall]:
    """Parse reassembled tool call buffers into ToolCall contracts."""
    calls: list[ToolCall] = []
    for idx in sorted(buffers):
        slot = buffers[idx]
        name = slot["name"].strip() or f"tool_{idx}"
        args, raw_args, parse_error = parse_tool_arguments(slot["arguments"])
        calls.append(
            ToolCall(
                name=name,
                arguments=args,
                raw_arguments=raw_args,
                parse_error=parse_error,
            )
        )
    return calls


__all__ = ["OpenAICompatBackend"]
