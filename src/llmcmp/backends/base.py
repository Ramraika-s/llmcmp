"""Shared backend protocol, request model, HTTP helpers, and factory."""

from __future__ import annotations

import json
from typing import Any, Protocol

import httpx
from pydantic import Field

from llmcmp.models import (
    BackendKind,
    GenerationParams,
    ModelTarget,
    RunResult,
    RunTimings,
    StrictModel,
    ToolDefinition,
)


class BackendRequest(StrictModel):
    """Normalized inference request passed to any backend adapter."""

    prompt: str
    system_prompt: str | None = None
    tools: list[ToolDefinition] = Field(default_factory=list)
    params: GenerationParams = Field(default_factory=GenerationParams)


class InferenceBackend(Protocol):
    """Protocol implemented by all LLM inference backend adapters."""

    async def generate(self, target: ModelTarget, request: BackendRequest) -> RunResult:
        """Execute a single streaming inference call and return normalized RunResult."""
        ...

    async def warmup(self, target: ModelTarget, timeout_s: float = 60.0) -> RunResult:
        """Execute a minimal 1-token warmup request so cold model load happens early."""
        ...


def make_warmup_request(timeout_s: float = 60.0) -> BackendRequest:
    """Build a minimal 1-token warmup BackendRequest."""
    return BackendRequest(
        prompt="hi",
        params=GenerationParams(temperature=0.0, max_tokens=1, timeout_s=timeout_s),
    )


def resolve_system_prompt(request: BackendRequest) -> str | None:
    """Resolve effective system prompt, preferring case-level over params-level."""
    return (
        request.system_prompt if request.system_prompt is not None else request.params.system_prompt
    )


def build_messages(prompt: str, system_prompt: str | None) -> list[dict[str, str]]:
    """Build OpenAI/Ollama chat messages list."""
    messages: list[dict[str, str]] = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return messages


def build_openai_tools(tools: list[ToolDefinition]) -> list[dict[str, Any]]:
    """Convert ToolDefinition models into OpenAI-compatible tool schemas."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        }
        for tool in tools
    ]


def build_chat_completions_url(base_url: str) -> str:
    """Build `/v1/chat/completions` URL without duplicating `/v1`."""
    cleaned = base_url.strip().rstrip("/")
    if cleaned.endswith("/v1"):
        return f"{cleaned}/chat/completions"
    return f"{cleaned}/v1/chat/completions"


def parse_tool_arguments(
    raw: str | dict[str, Any],
) -> tuple[dict[str, Any], str | None, str | None]:
    """Parse tool call arguments from a dict or JSON string without raising.

    Returns ``(arguments_dict, raw_arguments, parse_error)``.
    """
    if isinstance(raw, dict):
        return raw, None, None

    if isinstance(raw, str):
        if not raw.strip():
            return {}, raw, None
        try:
            decoded = json.loads(raw)
        except json.JSONDecodeError as exc:
            return {}, raw, f"Invalid tool arguments JSON: {exc.msg}"
        if not isinstance(decoded, dict):
            return (
                {},
                raw,
                f"Expected JSON object for tool arguments, got {type(decoded).__name__}",
            )
        return decoded, raw, None

    return {}, str(raw), f"Unsupported tool arguments type: {type(raw).__name__}"


def compute_client_tps(completion_tokens: int | None, generation_ms: float) -> float | None:
    """Safely compute client-side tokens/sec, returning None if inputs are invalid."""
    if completion_tokens is None or completion_tokens <= 0 or generation_ms <= 0.0:
        return None
    return completion_tokens / (generation_ms / 1000.0)


def make_error_result(error: str, total_ms: float) -> RunResult:
    """Create a uniform failed RunResult."""
    return RunResult(
        content="",
        tool_calls=[],
        timings=RunTimings(total_ms=max(0.0, total_ms), timing_source="client"),
        finish_reason="error",
        error=error,
    )


def _extract_error_detail(raw_body: str) -> str:
    """Extract a concise error message from Ollama/OpenAI JSON error payloads."""
    cleaned = raw_body.strip()
    if not cleaned:
        return ""
    try:
        decoded = json.loads(cleaned)
    except json.JSONDecodeError:
        return cleaned

    if isinstance(decoded, dict) and "error" in decoded:
        err_val = decoded["error"]
        if isinstance(err_val, str) and err_val.strip():
            return err_val.strip()
        if isinstance(err_val, dict):
            msg = err_val.get("message")
            if isinstance(msg, str) and msg.strip():
                return msg.strip()
    return cleaned


async def format_http_status_error(exc: httpx.HTTPStatusError, max_chars: int = 200) -> str:
    """Safely read and format an HTTPStatusError from a streaming response."""
    status = exc.response.status_code
    body = ""
    try:
        if not exc.response.is_closed:
            await exc.response.aread()
        body = exc.response.text.strip()
    except Exception:
        try:
            body = exc.response.text.strip()
        except Exception:
            body = ""

    detail = _extract_error_detail(body)
    if len(detail) > max_chars:
        detail = f"{detail[:max_chars]}..."
    return f"HTTP {status}: {detail}" if detail else f"HTTP {status}"


def create_backend(kind: BackendKind, client: httpx.AsyncClient) -> InferenceBackend:
    """Instantiate the inference backend adapter bound to a shared httpx.AsyncClient."""
    if kind == BackendKind.OPENAI_COMPAT:
        from llmcmp.backends.openai_compat import OpenAICompatBackend

        return OpenAICompatBackend(client)
    if kind == BackendKind.LLAMACPP:
        from llmcmp.backends.llamacpp import LlamaCppBackend

        return LlamaCppBackend(client)
    if kind == BackendKind.OLLAMA:
        from llmcmp.backends.ollama import OllamaBackend

        return OllamaBackend(client)
    raise ValueError(f"Unsupported backend kind: {kind}")


__all__ = [
    "BackendRequest",
    "InferenceBackend",
    "build_chat_completions_url",
    "build_messages",
    "build_openai_tools",
    "compute_client_tps",
    "create_backend",
    "format_http_status_error",
    "make_error_result",
    "make_warmup_request",
    "parse_tool_arguments",
    "resolve_system_prompt",
]
