"""Local environment and inference server diagnostics for llmcmp."""

from __future__ import annotations

import asyncio
import contextlib
import os
import platform
import stat
import time
from pathlib import Path
from typing import Any

import httpx
from pydantic import Field

from llmcmp import __version__
from llmcmp.auth import AuthError, get_api_url, get_credentials_path, load_credentials, verify_token
from llmcmp.models import BackendKind, StrictModel
from llmcmp.validator import ValidationReport, validate_suite_file

_DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
_DEFAULT_LLAMACPP_HOST = "http://127.0.0.1:8080"
_DEFAULT_LMSTUDIO_BASE = "http://127.0.0.1:1234/v1"
_DEFAULT_VLLM_BASE = "http://127.0.0.1:8000/v1"


class EndpointCheck(StrictModel):
    """Result of probing a single local inference server endpoint."""

    name: str
    backend: BackendKind
    base_url: str
    probe_url: str
    reachable: bool
    status: str
    model_count: int = Field(default=0, ge=0)
    models: list[str] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0, ge=0.0)
    detail: str | None = None


class CloudCheck(StrictModel):
    """Result of verifying llmcmp Cloud authentication when `--cloud` is requested."""

    checked: bool
    ok: bool = False
    api_url: str
    email: str | None = None
    org_count: int = Field(default=0, ge=0)
    organizations: list[str] = Field(default_factory=list)
    error: str | None = None


class DoctorReport(StrictModel):
    """Structured diagnostic report produced by `lcmp doctor`."""

    version: str
    python_version: str
    platform: str
    credentials_path: str
    credentials_exists: bool
    credentials_permissions_ok: bool | None = None
    credentials_mode: str | None = None
    api_key_env_set: bool
    endpoints: list[EndpointCheck] = Field(default_factory=list)
    suite_validation: ValidationReport | None = None
    cloud: CloudCheck | None = None
    next_step: str | None = None


def _normalize_url(raw: str, default: str, *, allow_scheme_prepend: bool = True) -> str:
    cleaned = raw.strip()
    if not cleaned:
        return default
    if allow_scheme_prepend and not cleaned.startswith(("http://", "https://")):
        cleaned = f"http://{cleaned}"
    return cleaned.rstrip("/")


def _extract_openai_model_ids(payload: Any) -> list[str]:
    if not isinstance(payload, dict):
        return []
    data = payload.get("data")
    if not isinstance(data, list):
        return []
    ids: list[str] = []
    for item in data:
        if isinstance(item, dict) and item.get("id") is not None:
            model_id = str(item["id"]).strip()
            if model_id:
                ids.append(model_id)
    return ids


async def _probe_ollama(client: httpx.AsyncClient, timeout_s: float) -> EndpointCheck:
    base_url = _normalize_url(os.environ.get("OLLAMA_HOST") or "", _DEFAULT_OLLAMA_HOST)
    probe_url = f"{base_url}/api/tags"
    t_start = time.perf_counter()
    try:
        resp = await client.get(probe_url, timeout=timeout_s)
        latency_ms = (time.perf_counter() - t_start) * 1000.0
    except httpx.RequestError as exc:
        return EndpointCheck(
            name="Ollama",
            backend=BackendKind.OLLAMA,
            base_url=base_url,
            probe_url=probe_url,
            reachable=False,
            status="unreachable",
            latency_ms=(time.perf_counter() - t_start) * 1000.0,
            detail=f"{type(exc).__name__}: {exc}",
        )

    if resp.status_code != 200:
        return EndpointCheck(
            name="Ollama",
            backend=BackendKind.OLLAMA,
            base_url=base_url,
            probe_url=probe_url,
            reachable=False,
            status=f"http_{resp.status_code}",
            latency_ms=latency_ms,
            detail=f"HTTP {resp.status_code}",
        )

    names: list[str] = []
    with contextlib.suppress(ValueError):
        payload = resp.json()
        if isinstance(payload, dict) and isinstance(payload.get("models"), list):
            for entry in payload["models"]:
                if isinstance(entry, dict):
                    raw_name = entry.get("name") or entry.get("model")
                    if isinstance(raw_name, str) and raw_name.strip():
                        names.append(raw_name.strip())

    return EndpointCheck(
        name="Ollama",
        backend=BackendKind.OLLAMA,
        base_url=base_url,
        probe_url=probe_url,
        reachable=True,
        status="ok",
        model_count=len(names),
        models=names[:5],
        latency_ms=latency_ms,
    )


async def _probe_llamacpp(client: httpx.AsyncClient, timeout_s: float) -> EndpointCheck:
    raw_host = os.environ.get("LLAMACPP_HOST") or os.environ.get("LLAMACPP_URL") or ""
    base_url = _normalize_url(raw_host, _DEFAULT_LLAMACPP_HOST)
    root_url = base_url[:-3] if base_url.endswith("/v1") else base_url
    probe_url = f"{root_url}/health"
    t_start = time.perf_counter()
    try:
        resp = await client.get(probe_url, timeout=timeout_s)
        latency_ms = (time.perf_counter() - t_start) * 1000.0
    except httpx.RequestError as exc:
        return EndpointCheck(
            name="llama.cpp (llama-server)",
            backend=BackendKind.LLAMACPP,
            base_url=root_url,
            probe_url=probe_url,
            reachable=False,
            status="unreachable",
            latency_ms=(time.perf_counter() - t_start) * 1000.0,
            detail=f"{type(exc).__name__}: {exc}",
        )

    if resp.status_code != 200:
        return EndpointCheck(
            name="llama.cpp (llama-server)",
            backend=BackendKind.LLAMACPP,
            base_url=root_url,
            probe_url=probe_url,
            reachable=False,
            status=f"http_{resp.status_code}",
            latency_ms=latency_ms,
            detail=f"HTTP {resp.status_code}",
        )

    models: list[str] = []
    with contextlib.suppress(httpx.RequestError, ValueError):
        models_resp = await client.get(f"{root_url}/v1/models", timeout=timeout_s)
        if models_resp.status_code == 200:
            models = _extract_openai_model_ids(models_resp.json())

    return EndpointCheck(
        name="llama.cpp (llama-server)",
        backend=BackendKind.LLAMACPP,
        base_url=root_url,
        probe_url=probe_url,
        reachable=True,
        status="ok",
        model_count=len(models),
        models=models[:5],
        latency_ms=latency_ms,
    )


async def _probe_openai_server(
    *,
    name: str,
    base_url: str,
    client: httpx.AsyncClient,
    timeout_s: float,
) -> EndpointCheck:
    probe_url = f"{base_url.rstrip('/')}/models"
    t_start = time.perf_counter()
    try:
        resp = await client.get(probe_url, timeout=timeout_s)
        latency_ms = (time.perf_counter() - t_start) * 1000.0
    except httpx.RequestError as exc:
        return EndpointCheck(
            name=name,
            backend=BackendKind.OPENAI_COMPAT,
            base_url=base_url,
            probe_url=probe_url,
            reachable=False,
            status="unreachable",
            latency_ms=(time.perf_counter() - t_start) * 1000.0,
            detail=f"{type(exc).__name__}: {exc}",
        )

    if resp.status_code != 200:
        return EndpointCheck(
            name=name,
            backend=BackendKind.OPENAI_COMPAT,
            base_url=base_url,
            probe_url=probe_url,
            reachable=False,
            status=f"http_{resp.status_code}",
            latency_ms=latency_ms,
            detail=f"HTTP {resp.status_code}",
        )

    models: list[str] = []
    with contextlib.suppress(ValueError):
        models = _extract_openai_model_ids(resp.json())

    return EndpointCheck(
        name=name,
        backend=BackendKind.OPENAI_COMPAT,
        base_url=base_url,
        probe_url=probe_url,
        reachable=True,
        status="ok",
        model_count=len(models),
        models=models[:5],
        latency_ms=latency_ms,
    )


async def _check_cloud_auth(client: httpx.AsyncClient, timeout_s: float) -> CloudCheck:
    api_url = get_api_url()
    try:
        creds = load_credentials()
    except AuthError as exc:
        return CloudCheck(checked=True, ok=False, api_url=api_url, error=str(exc))

    if creds is None:
        return CloudCheck(
            checked=True,
            ok=False,
            api_url=api_url,
            error="Not logged in. Run `lcmp auth login` or set LLMCMP_API_KEY.",
        )

    effective_url = (creds.api_url or api_url).rstrip("/")
    try:
        identity = await verify_token(
            creds.token,
            api_url=effective_url,
            client=client,
            timeout_s=max(timeout_s, 10.0),
        )
    except AuthError as exc:
        return CloudCheck(checked=True, ok=False, api_url=effective_url, error=str(exc))

    org_slugs = [org.slug for org in identity.organizations]
    return CloudCheck(
        checked=True,
        ok=True,
        api_url=effective_url,
        email=identity.email,
        org_count=len(org_slugs),
        organizations=org_slugs,
    )


def _recommend_next_step(
    endpoints: list[EndpointCheck],
    suite_validation: ValidationReport | None,
) -> str:
    suite_flag = f" --suite {suite_validation.suite_path}" if suite_validation is not None else ""
    for ep in endpoints:
        if ep.reachable and ep.models:
            first_model = ep.models[0]
            if ep.backend == BackendKind.OLLAMA:
                return f"lcmp run ollama:{first_model}{suite_flag}"
            if ep.backend == BackendKind.LLAMACPP:
                return f"lcmp run llamacpp:{first_model}@{ep.base_url}{suite_flag}"
            return f"lcmp run openai:{first_model}@{ep.base_url}{suite_flag}"

    for ep in endpoints:
        if ep.reachable:
            if ep.backend == BackendKind.OLLAMA:
                return "ollama pull llama3.2:3b && lcmp run ollama:llama3.2:3b"
            if ep.backend == BackendKind.LLAMACPP:
                return f"lcmp run llamacpp:local-model@{ep.base_url}{suite_flag}"
            return f"lcmp run openai:local-model@{ep.base_url}{suite_flag}"

    return (
        "Start a local inference server (e.g. `ollama serve`) or run `lcmp init` "
        "to scaffold a suite."
    )


async def run_doctor(
    *,
    cloud: bool = False,
    suite_path: Path | None = None,
    timeout_s: float = 1.5,
    client: httpx.AsyncClient | None = None,
) -> DoctorReport:
    """Inspect local environment, inference endpoints, optional suite, and optional cloud auth."""
    creds_path = get_credentials_path()
    creds_exists = creds_path.is_file()
    creds_perms_ok: bool | None = None
    creds_mode: str | None = None
    if creds_exists and os.name == "posix":
        mode = stat.S_IMODE(creds_path.stat().st_mode)
        creds_mode = oct(mode)
        creds_perms_ok = mode == 0o600

    api_key_env_set = bool((os.environ.get("LLMCMP_API_KEY") or "").strip())

    async with contextlib.AsyncExitStack() as stack:
        active_client = (
            client if client is not None else await stack.enter_async_context(httpx.AsyncClient())
        )
        endpoints = list(
            await asyncio.gather(
                _probe_ollama(active_client, timeout_s),
                _probe_llamacpp(active_client, timeout_s),
                _probe_openai_server(
                    name="LM Studio",
                    base_url=_DEFAULT_LMSTUDIO_BASE,
                    client=active_client,
                    timeout_s=timeout_s,
                ),
                _probe_openai_server(
                    name="vLLM",
                    base_url=_DEFAULT_VLLM_BASE,
                    client=active_client,
                    timeout_s=timeout_s,
                ),
            )
        )
        cloud_check = await _check_cloud_auth(active_client, timeout_s) if cloud else None

    resolved_suite_path: Path | None = suite_path
    if resolved_suite_path is None:
        default_eval = Path.cwd() / "eval.yaml"
        if default_eval.is_file():
            resolved_suite_path = default_eval

    suite_validation = (
        validate_suite_file(resolved_suite_path) if resolved_suite_path is not None else None
    )

    return DoctorReport(
        version=__version__,
        python_version=platform.python_version(),
        platform=platform.platform(),
        credentials_path=str(creds_path),
        credentials_exists=creds_exists,
        credentials_permissions_ok=creds_perms_ok,
        credentials_mode=creds_mode,
        api_key_env_set=api_key_env_set,
        endpoints=endpoints,
        suite_validation=suite_validation,
        cloud=cloud_check,
        next_step=_recommend_next_step(endpoints, suite_validation),
    )


__all__ = [
    "CloudCheck",
    "DoctorReport",
    "EndpointCheck",
    "run_doctor",
]
