"""Unit tests for llmcmp.backends using respx (no live network calls)."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from llmcmp.backends import (
    BackendRequest,
    LlamaCppBackend,
    OllamaBackend,
    OpenAICompatBackend,
    create_backend,
)
from llmcmp.backends.base import build_chat_completions_url
from llmcmp.models import BackendKind, GenerationParams, ModelTarget, ToolDefinition


def _sse_body(*events: dict[str, object] | str, include_comment: bool = False) -> bytes:
    lines: list[str] = []
    if include_comment:
        lines.append(": keep-alive comment")
        lines.append("")
    for event in events:
        if isinstance(event, str):
            lines.append(f"data: {event}")
        else:
            lines.append(f"data: {json.dumps(event)}")
        lines.append("")
    return "\n".join(lines).encode("utf-8")


def _ndjson_body(*frames: dict[str, object]) -> bytes:
    return "\n".join(json.dumps(frame) for frame in frames).encode("utf-8") + b"\n"


def test_build_chat_completions_url_normalization() -> None:
    """URL normalization handles bare host and /v1 suffix without /v1/v1 duplication."""
    assert (
        build_chat_completions_url("http://127.0.0.1:8080")
        == "http://127.0.0.1:8080/v1/chat/completions"
    )
    assert (
        build_chat_completions_url("http://127.0.0.1:8080/")
        == "http://127.0.0.1:8080/v1/chat/completions"
    )
    assert (
        build_chat_completions_url("http://127.0.0.1:1234/v1")
        == "http://127.0.0.1:1234/v1/chat/completions"
    )
    assert (
        build_chat_completions_url("http://127.0.0.1:1234/v1/")
        == "http://127.0.0.1:1234/v1/chat/completions"
    )


async def test_openai_compat_sse_streaming_and_auth_header() -> None:
    """OpenAICompatBackend streams SSE chunks, captures usage, and sends Bearer auth."""
    target = ModelTarget(
        backend=BackendKind.OPENAI_COMPAT,
        model="local-qwen",
        base_url="http://127.0.0.1:1234/v1",
        api_key="sk-secret-key",
    )
    sse = _sse_body(
        {"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {"content": "Hello "}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {"content": "world!"}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 14, "completion_tokens": 2}},
        "[DONE]",
        include_comment=True,
    )

    with respx.mock(assert_all_called=True) as router:
        route = router.post("http://127.0.0.1:1234/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                content=sse,
                headers={"Content-Type": "text/event-stream"},
            )
        )
        async with httpx.AsyncClient() as client:
            backend = OpenAICompatBackend(client)
            result = await backend.generate(
                target,
                BackendRequest(
                    prompt="Greet me",
                    params=GenerationParams(temperature=0.0, max_tokens=32, seed=7),
                ),
            )

    assert route.called
    sent_headers = route.calls[0].request.headers
    assert sent_headers["authorization"] == "Bearer sk-secret-key"

    assert result.error is None
    assert result.content == "Hello world!"
    assert result.finish_reason == "stop"
    assert result.timings.prompt_tokens == 14
    assert result.timings.completion_tokens == 2
    assert result.timings.ttft_ms is not None and result.timings.ttft_ms >= 0.0
    assert result.timings.total_ms >= 0.0
    assert result.timings.tokens_per_sec is not None and result.timings.tokens_per_sec > 0.0
    assert result.timings.timing_source == "client"


async def test_openai_compat_sse_fragmented_and_malformed_tool_calls() -> None:
    """Reassemble multi-chunk tool calls by index and record malformed JSON without raising."""
    target = ModelTarget(
        backend=BackendKind.OPENAI_COMPAT,
        model="tool-model",
        base_url="http://127.0.0.1:8000",
    )
    sse = _sse_body(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"name": "get_weather", "arguments": '{"ci'}},
                            {"index": 1, "function": {"name": "get_time", "arguments": '{"tz":'}},
                        ]
                    },
                }
            ]
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": 'ty": "Tokyo"}'}},
                            {"index": 1, "function": {"arguments": ' "Asia/Tokyo"}'}},
                            {
                                "index": 2,
                                "function": {"name": "broken", "arguments": "{not-valid-json"},
                            },
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        },
        "[DONE]",
    )

    with respx.mock(assert_all_called=True) as router:
        router.post("http://127.0.0.1:8000/v1/chat/completions").mock(
            return_value=httpx.Response(200, content=sse)
        )
        async with httpx.AsyncClient() as client:
            backend = OpenAICompatBackend(client)
            result = await backend.generate(
                target,
                BackendRequest(
                    prompt="Check Tokyo",
                    tools=[
                        ToolDefinition(
                            name="get_weather",
                            description="Get weather",
                            parameters={"type": "object"},
                        )
                    ],
                ),
            )

    assert result.error is None
    assert result.finish_reason == "tool_calls"
    assert len(result.tool_calls) == 3

    assert result.tool_calls[0].name == "get_weather"
    assert result.tool_calls[0].arguments == {"city": "Tokyo"}
    assert result.tool_calls[0].parse_error is None

    assert result.tool_calls[1].name == "get_time"
    assert result.tool_calls[1].arguments == {"tz": "Asia/Tokyo"}
    assert result.tool_calls[1].parse_error is None

    assert result.tool_calls[2].name == "broken"
    assert result.tool_calls[2].arguments == {}
    assert result.tool_calls[2].raw_arguments == "{not-valid-json"
    assert result.tool_calls[2].parse_error is not None


async def test_llamacpp_sse_native_timings_and_client_fallback() -> None:
    """LlamaCppBackend uses native timings when present and falls back to client otherwise."""
    target = ModelTarget(
        backend=BackendKind.LLAMACPP,
        model="qwen2.5-7b-q4",
        base_url="http://127.0.0.1:8080",
    )
    sse_with_timings = _sse_body(
        {"choices": [{"index": 0, "delta": {"content": "OK"}, "finish_reason": "stop"}]},
        {
            "choices": [],
            "timings": {
                "predicted_per_second": 64.5,
                "prompt_n": 22,
                "predicted_n": 48,
                "prompt_ms": 85.0,
                "predicted_ms": 744.1,
            },
        },
        "[DONE]",
    )
    sse_without_timings = _sse_body(
        {"choices": [{"index": 0, "delta": {"content": "Fallback"}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 4}},
        "[DONE]",
    )

    with respx.mock(assert_all_called=True) as router:
        route = router.post("http://127.0.0.1:8080/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(200, content=sse_with_timings),
                httpx.Response(200, content=sse_without_timings),
            ]
        )
        async with httpx.AsyncClient() as client:
            backend = LlamaCppBackend(client)
            server_res = await backend.generate(target, BackendRequest(prompt="test 1"))
            client_res = await backend.generate(target, BackendRequest(prompt="test 2"))

    assert route.call_count == 2

    assert server_res.content == "OK"
    assert server_res.timings.tokens_per_sec == pytest.approx(64.5)
    assert server_res.timings.prompt_tokens == 22
    assert server_res.timings.completion_tokens == 48
    assert server_res.timings.timing_source == "server"

    assert client_res.content == "Fallback"
    assert client_res.timings.prompt_tokens == 10
    assert client_res.timings.completion_tokens == 4
    assert client_res.timings.timing_source == "client"


async def test_ollama_ndjson_streaming_timings_and_tool_calls() -> None:
    """OllamaBackend parses NDJSON tool calls, nanosecond timings, and load_duration_ms."""
    target = ModelTarget(
        backend=BackendKind.OLLAMA,
        model="llama3.2:3b-q4",
        base_url="http://127.0.0.1:11434/",
    )
    ndjson = _ndjson_body(
        {"message": {"role": "assistant", "content": "Calling tool..."}, "done": False},
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "lookup", "arguments": {"id": 42}}}],
            },
            "done": False,
        },
        {
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 18,
            "eval_count": 40,
            "eval_duration": 500_000_000,  # 0.5s -> 80.0 tok/s
            "load_duration": 125_000_000,  # 125.0 ms
        },
    )

    with respx.mock(assert_all_called=True) as router:
        route = router.post("http://127.0.0.1:11434/api/chat").mock(
            return_value=httpx.Response(200, content=ndjson)
        )
        async with httpx.AsyncClient() as client:
            backend = OllamaBackend(client)
            result = await backend.generate(target, BackendRequest(prompt="Lookup 42"))

    assert route.called
    assert result.error is None
    assert result.content == "Calling tool..."
    assert result.finish_reason == "stop"
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "lookup"
    assert result.tool_calls[0].arguments == {"id": 42}
    assert result.timings.prompt_tokens == 18
    assert result.timings.completion_tokens == 40
    assert result.timings.load_duration_ms == pytest.approx(125.0)
    assert result.timings.tokens_per_sec == pytest.approx(80.0)
    assert result.timings.timing_source == "server"


async def test_shared_client_factory_and_warmup_all_backends() -> None:
    """Single shared httpx.AsyncClient drives create_backend and warmup for all 3 backends."""
    openai_target = ModelTarget(
        backend=BackendKind.OPENAI_COMPAT,
        model="m1",
        base_url="http://127.0.0.1:1234/v1",
    )
    llamacpp_target = ModelTarget(
        backend=BackendKind.LLAMACPP,
        model="m2",
        base_url="http://127.0.0.1:8080",
    )
    ollama_target = ModelTarget(
        backend=BackendKind.OLLAMA,
        model="m3",
        base_url="http://127.0.0.1:11434",
    )

    sse_ok = _sse_body(
        {"choices": [{"index": 0, "delta": {"content": "."}, "finish_reason": "stop"}]},
        "[DONE]",
    )
    ndjson_ok = _ndjson_body(
        {"message": {"role": "assistant", "content": "."}, "done": True, "done_reason": "stop"}
    )

    with respx.mock(assert_all_called=True) as router:
        r_openai = router.post("http://127.0.0.1:1234/v1/chat/completions").mock(
            return_value=httpx.Response(200, content=sse_ok)
        )
        r_llama = router.post("http://127.0.0.1:8080/v1/chat/completions").mock(
            return_value=httpx.Response(200, content=sse_ok)
        )
        r_ollama = router.post("http://127.0.0.1:11434/api/chat").mock(
            return_value=httpx.Response(200, content=ndjson_ok)
        )

        async with httpx.AsyncClient() as client:
            for target in (openai_target, llamacpp_target, ollama_target):
                backend = create_backend(target.backend, client)
                res = await backend.warmup(target)
                assert res.error is None

    assert json.loads(r_openai.calls[0].request.content)["max_tokens"] == 1
    assert json.loads(r_llama.calls[0].request.content)["max_tokens"] == 1
    assert json.loads(r_ollama.calls[0].request.content)["options"]["num_predict"] == 1


async def test_backend_resilient_error_handling() -> None:
    """HTTP 500, ConnectError, and ReadTimeout return failed RunResult without raising."""
    openai_target = ModelTarget(
        backend=BackendKind.OPENAI_COMPAT,
        model="m1",
        base_url="http://127.0.0.1:1234/v1",
    )
    ollama_target = ModelTarget(
        backend=BackendKind.OLLAMA,
        model="m2",
        base_url="http://127.0.0.1:11434",
    )

    with respx.mock(assert_all_called=True) as router:
        router.post("http://127.0.0.1:1234/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(500, text="Internal Server Error"),
                httpx.ConnectError("Connection refused"),
            ]
        )
        router.post("http://127.0.0.1:11434/api/chat").mock(
            side_effect=httpx.ReadTimeout("Timed out")
        )

        async with httpx.AsyncClient() as client:
            openai_backend = create_backend(BackendKind.OPENAI_COMPAT, client)
            ollama_backend = create_backend(BackendKind.OLLAMA, client)

            err_500 = await openai_backend.generate(openai_target, BackendRequest(prompt="hi"))
            err_conn = await openai_backend.generate(openai_target, BackendRequest(prompt="hi"))
            err_timeout = await ollama_backend.generate(ollama_target, BackendRequest(prompt="hi"))

    for res, expected_substr in (
        (err_500, "HTTP 500"),
        (err_conn, "ConnectError"),
        (err_timeout, "ReadTimeout"),
    ):
        assert res.error is not None and expected_substr in res.error
        assert res.finish_reason == "error"
        assert res.timings.total_ms >= 0.0


async def test_streamed_http_error_json_body_extraction() -> None:
    """Streamed 404/400 JSON error bodies are read before closing and extracted cleanly."""
    openai_target = ModelTarget(
        backend=BackendKind.OPENAI_COMPAT,
        model="m1",
        base_url="http://127.0.0.1:1234/v1",
    )
    ollama_target = ModelTarget(
        backend=BackendKind.OLLAMA,
        model="llama3.1:8b",
        base_url="http://127.0.0.1:11434",
    )

    ollama_stream = httpx.ByteStream(
        json.dumps({"error": "model 'llama3.1:8b' not found"}).encode()
    )
    openai_stream = httpx.ByteStream(
        json.dumps({"error": {"message": "context length exceeded"}}).encode()
    )

    with respx.mock(assert_all_called=True) as router:
        router.post("http://127.0.0.1:11434/api/chat").mock(
            return_value=httpx.Response(404, stream=ollama_stream)
        )
        router.post("http://127.0.0.1:1234/v1/chat/completions").mock(
            return_value=httpx.Response(400, stream=openai_stream)
        )

        async with httpx.AsyncClient() as client:
            ollama_res = await create_backend(BackendKind.OLLAMA, client).generate(
                ollama_target, BackendRequest(prompt="hi")
            )
            openai_res = await create_backend(BackendKind.OPENAI_COMPAT, client).generate(
                openai_target, BackendRequest(prompt="hi")
            )

    assert ollama_res.error == "HTTP 404: model 'llama3.1:8b' not found"
    assert openai_res.error == "HTTP 400: context length exceeded"
