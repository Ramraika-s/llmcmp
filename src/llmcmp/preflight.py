"""Fast pre-flight server health and model availability probes."""

from __future__ import annotations

import contextlib
import re
import time
from collections.abc import Sequence
from typing import Any

import httpx
from pydantic import Field

from llmcmp.backends.base import format_http_status_error
from llmcmp.models import BackendKind, ModelTarget, StrictModel

_NUM_CTX_RE = re.compile(r"\bnum_ctx\s+(\d+)")
_LOW_CONTEXT_THRESHOLD = 4096


class PreflightCheckResult(StrictModel):
    """Outcome of probing a single ModelTarget before running evaluation."""

    target: ModelTarget
    ok: bool
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)
    context_length: int | None = None
    quantization: str | None = None
    parameter_size: str | None = None
    latency_ms: float = Field(ge=0.0)


def _build_openai_models_url(base_url: str) -> str:
    """Build `/v1/models` URL without duplicating `/v1`."""
    cleaned = base_url.strip().rstrip("/")
    if cleaned.endswith("/v1"):
        return f"{cleaned}/models"
    return f"{cleaned}/v1/models"


def _extract_ollama_context_length(payload: dict[str, Any]) -> int | None:
    """Extract context length from Ollama `/api/show` `model_info` or `parameters`."""
    model_info = payload.get("model_info")
    if isinstance(model_info, dict):
        for key, value in model_info.items():
            if isinstance(key, str) and key.endswith(".context_length") and isinstance(value, int):
                return value

    parameters = payload.get("parameters")
    if isinstance(parameters, str):
        match = _NUM_CTX_RE.search(parameters)
        if match:
            return int(match.group(1))
    return None


def _low_context_warnings(context_length: int | None) -> list[str]:
    """Warn when a model's context window is smaller than 4096 tokens."""
    if context_length is not None and context_length < _LOW_CONTEXT_THRESHOLD:
        return [
            f"Low context window ({context_length} tokens) may truncate "
            "long prompts or tool definitions."
        ]
    return []


async def _check_ollama(
    target: ModelTarget,
    client: httpx.AsyncClient,
    timeout_s: float,
    t_start: float,
) -> PreflightCheckResult:
    base = target.base_url.strip().rstrip("/")
    response = await client.post(
        f"{base}/api/show",
        json={"model": target.model},
        timeout=timeout_s,
    )
    if response.status_code >= 400:
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            err_msg = await format_http_status_error(exc)
            if response.status_code == 404:
                err_msg = f"{err_msg} (Run: ollama pull {target.model})"
            return PreflightCheckResult(
                target=target,
                ok=False,
                error=err_msg,
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
            )

    payload = response.json() if response.content else {}
    if not isinstance(payload, dict):
        payload = {}

    details = payload.get("details")
    quantization: str | None = None
    parameter_size: str | None = None
    if isinstance(details, dict):
        q = details.get("quantization_level")
        if isinstance(q, str) and q.strip():
            quantization = q.strip()
        p = details.get("parameter_size")
        if isinstance(p, str) and p.strip():
            parameter_size = p.strip()

    ctx_len = _extract_ollama_context_length(payload)
    return PreflightCheckResult(
        target=target,
        ok=True,
        warnings=_low_context_warnings(ctx_len),
        context_length=ctx_len,
        quantization=quantization,
        parameter_size=parameter_size,
        latency_ms=(time.perf_counter() - t_start) * 1000.0,
    )


async def _check_llamacpp(
    target: ModelTarget,
    client: httpx.AsyncClient,
    timeout_s: float,
    t_start: float,
) -> PreflightCheckResult:
    base = target.base_url.strip().rstrip("/")
    base_root = base[:-3] if base.endswith("/v1") else base

    health_resp = await client.get(f"{base_root}/health", timeout=timeout_s)
    if health_resp.status_code == 404:
        models_resp = await client.get(_build_openai_models_url(base), timeout=timeout_s)
        if models_resp.status_code >= 400:
            try:
                models_resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                return PreflightCheckResult(
                    target=target,
                    ok=False,
                    error=await format_http_status_error(exc),
                    latency_ms=(time.perf_counter() - t_start) * 1000.0,
                )
    elif health_resp.status_code >= 400:
        try:
            health_resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            return PreflightCheckResult(
                target=target,
                ok=False,
                error=await format_http_status_error(exc),
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
            )

    ctx_len: int | None = None
    with contextlib.suppress(Exception):
        props_resp = await client.get(f"{base_root}/props", timeout=timeout_s)
        if props_resp.status_code == 200:
            props = props_resp.json()
            if isinstance(props, dict):
                dgs = props.get("default_generation_settings")
                if isinstance(dgs, dict) and isinstance(dgs.get("n_ctx"), int):
                    ctx_len = dgs["n_ctx"]

    return PreflightCheckResult(
        target=target,
        ok=True,
        warnings=_low_context_warnings(ctx_len),
        context_length=ctx_len,
        latency_ms=(time.perf_counter() - t_start) * 1000.0,
    )


async def _check_openai_compat(
    target: ModelTarget,
    client: httpx.AsyncClient,
    timeout_s: float,
    t_start: float,
) -> PreflightCheckResult:
    headers: dict[str, str] = {}
    if target.api_key:
        headers["Authorization"] = f"Bearer {target.api_key}"

    response = await client.get(
        _build_openai_models_url(target.base_url),
        headers=headers,
        timeout=timeout_s,
    )
    if response.status_code in (404, 405):
        return PreflightCheckResult(
            target=target,
            ok=True,
            warnings=["Server does not expose /v1/models; skipping model list check."],
            latency_ms=(time.perf_counter() - t_start) * 1000.0,
        )

    if response.status_code >= 400:
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            return PreflightCheckResult(
                target=target,
                ok=False,
                error=await format_http_status_error(exc),
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
            )

    warnings: list[str] = []
    with contextlib.suppress(Exception):
        payload = response.json()
        if isinstance(payload, dict) and isinstance(payload.get("data"), list):
            ids = [
                str(item["id"])
                for item in payload["data"]
                if isinstance(item, dict) and item.get("id") is not None
            ]
            if ids and target.model not in ids:
                preview = ", ".join(ids[:5])
                warnings.append(
                    f"Model '{target.model}' not listed in /v1/models (available: {preview})."
                )

    return PreflightCheckResult(
        target=target,
        ok=True,
        warnings=warnings,
        latency_ms=(time.perf_counter() - t_start) * 1000.0,
    )


async def check_target(
    target: ModelTarget,
    client: httpx.AsyncClient,
    *,
    timeout_s: float = 10.0,
) -> PreflightCheckResult:
    """Probe a single ModelTarget's server health and model availability."""
    t_start = time.perf_counter()
    try:
        if target.backend == BackendKind.OLLAMA:
            return await _check_ollama(target, client, timeout_s, t_start)
        if target.backend == BackendKind.LLAMACPP:
            return await _check_llamacpp(target, client, timeout_s, t_start)
        return await _check_openai_compat(target, client, timeout_s, t_start)
    except httpx.RequestError as exc:
        return PreflightCheckResult(
            target=target,
            ok=False,
            error=f"Cannot reach {target.base_url}: {type(exc).__name__}: {exc}",
            latency_ms=(time.perf_counter() - t_start) * 1000.0,
        )


async def run_preflight(
    targets: Sequence[ModelTarget],
    *,
    client: httpx.AsyncClient | None = None,
    timeout_s: float = 10.0,
) -> list[PreflightCheckResult]:
    """Probe unique targets in order using a single shared httpx.AsyncClient."""
    seen: set[tuple[BackendKind, str, str]] = set()
    unique_targets: list[ModelTarget] = []
    for target in targets:
        key = (target.backend, target.base_url.strip().rstrip("/"), target.model)
        if key not in seen:
            seen.add(key)
            unique_targets.append(target)

    async with contextlib.AsyncExitStack() as stack:
        active_client = (
            client if client is not None else await stack.enter_async_context(httpx.AsyncClient())
        )
        return [
            await check_target(target, active_client, timeout_s=timeout_s)
            for target in unique_targets
        ]


__all__ = [
    "PreflightCheckResult",
    "check_target",
    "run_preflight",
]
