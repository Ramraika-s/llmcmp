"""Unit tests for llmcmp.preflight using respx (no live network calls)."""

from __future__ import annotations

import json

import httpx
import respx

from llmcmp.models import BackendKind, ModelTarget
from llmcmp.preflight import check_target, run_preflight


async def test_preflight_ollama_ok_and_low_context_warning() -> None:
    """Ollama 200 /api/show extracts quantization, parameter_size, and warns on ctx < 4096."""
    target = ModelTarget(
        backend=BackendKind.OLLAMA,
        model="llama3.2:3b-instruct-q4_K_M",
        base_url="http://127.0.0.1:11434",
    )
    payload = {
        "details": {"quantization_level": "Q4_K_M", "parameter_size": "3.2B"},
        "model_info": {"llama.context_length": 2048},
    }

    with respx.mock(assert_all_called=True) as router:
        router.post("http://127.0.0.1:11434/api/show").mock(
            return_value=httpx.Response(200, json=payload)
        )
        async with httpx.AsyncClient() as client:
            res = await check_target(target, client)

    assert res.ok is True
    assert res.quantization == "Q4_K_M"
    assert res.parameter_size == "3.2B"
    assert res.context_length == 2048
    assert len(res.warnings) == 1
    assert "Low context window (2048 tokens)" in res.warnings[0]


async def test_preflight_ollama_404_includes_pull_hint() -> None:
    """Ollama 404 /api/show returns ok=False with body error and ollama pull hint."""
    target = ModelTarget(
        backend=BackendKind.OLLAMA,
        model="llama3.1:8b",
        base_url="http://127.0.0.1:11434",
    )
    stream = httpx.ByteStream(json.dumps({"error": "model 'llama3.1:8b' not found"}).encode())

    with respx.mock(assert_all_called=True) as router:
        router.post("http://127.0.0.1:11434/api/show").mock(
            return_value=httpx.Response(404, stream=stream)
        )
        async with httpx.AsyncClient() as client:
            res = await check_target(target, client)

    assert res.ok is False
    assert res.error is not None
    assert "HTTP 404: model 'llama3.1:8b' not found" in res.error
    assert "ollama pull llama3.1:8b" in res.error


async def test_preflight_llamacpp_health_props_and_503() -> None:
    """llama.cpp /health + /props extracts n_ctx, /health 404 falls back, 503 fails."""
    target = ModelTarget(
        backend=BackendKind.LLAMACPP,
        model="local-q4",
        base_url="http://127.0.0.1:8080/v1",
    )

    with respx.mock(assert_all_called=True) as router:
        router.get("http://127.0.0.1:8080/health").mock(
            side_effect=[
                httpx.Response(200, json={"status": "ok"}),
                httpx.Response(503, text="Loading model"),
                httpx.Response(404),
            ]
        )
        router.get("http://127.0.0.1:8080/props").mock(
            side_effect=[
                httpx.Response(200, json={"default_generation_settings": {"n_ctx": 8192}}),
                httpx.Response(404),
            ]
        )
        router.get("http://127.0.0.1:8080/v1/models").mock(
            return_value=httpx.Response(200, json={"data": [{"id": "local-q4"}]})
        )

        async with httpx.AsyncClient() as client:
            ok_res = await check_target(target, client)
            loading_res = await check_target(target, client)
            fallback_res = await check_target(target, client)

    assert ok_res.ok is True
    assert ok_res.context_length == 8192
    assert ok_res.warnings == []

    assert loading_res.ok is False
    assert loading_res.error is not None and "HTTP 503" in loading_res.error

    assert fallback_res.ok is True


async def test_preflight_openai_compat_variants_and_connect_error() -> None:
    """OpenAI-compat /v1/models handles 200, missing model warning, 404, 401, and ConnectError."""
    target = ModelTarget(
        backend=BackendKind.OPENAI_COMPAT,
        model="qwen-7b",
        base_url="http://127.0.0.1:1234/v1",
        api_key="sk-test",
    )

    with respx.mock(assert_all_called=True) as router:
        route = router.get("http://127.0.0.1:1234/v1/models").mock(
            side_effect=[
                httpx.Response(200, json={"data": [{"id": "qwen-7b"}]}),
                httpx.Response(200, json={"data": [{"id": "m1"}, {"id": "m2"}]}),
                httpx.Response(404),
                httpx.Response(401, json={"error": {"message": "Invalid API key"}}),
                httpx.ConnectError("Connection refused"),
            ]
        )

        async with httpx.AsyncClient() as client:
            r_ok = await check_target(target, client)
            r_warn_missing = await check_target(target, client)
            r_warn_404 = await check_target(target, client)
            r_401 = await check_target(target, client)
            r_conn = await check_target(target, client)

    assert route.calls[0].request.headers["authorization"] == "Bearer sk-test"
    assert r_ok.ok is True and r_ok.warnings == []
    assert r_warn_missing.ok is True and "not listed" in r_warn_missing.warnings[0]
    assert r_warn_404.ok is True and "skipping model list check" in r_warn_404.warnings[0]
    assert r_401.ok is False and "HTTP 401: Invalid API key" in (r_401.error or "")
    assert r_conn.ok is False and "Cannot reach" in (r_conn.error or "")


async def test_run_preflight_deduplicates_targets() -> None:
    """run_preflight probes identical (backend, base_url, model) targets only once."""
    t1 = ModelTarget(
        backend=BackendKind.OLLAMA,
        model="qwen2.5:7b",
        base_url="http://127.0.0.1:11434/",
        alias="baseline",
    )
    t1_dup = ModelTarget(
        backend=BackendKind.OLLAMA,
        model="qwen2.5:7b",
        base_url="http://127.0.0.1:11434",
        alias="judge",
    )
    t2 = ModelTarget(
        backend=BackendKind.OLLAMA,
        model="qwen2.5:3b",
        base_url="http://127.0.0.1:11434",
        alias="candidate",
    )

    with respx.mock(assert_all_called=True) as router:
        route = router.post("http://127.0.0.1:11434/api/show").mock(
            return_value=httpx.Response(200, json={"details": {"quantization_level": "Q4_K_M"}})
        )
        results = await run_preflight([t1, t1_dup, t2])

    assert route.call_count == 2
    assert len(results) == 2
    assert results[0].target.model == "qwen2.5:7b"
    assert results[1].target.model == "qwen2.5:3b"
