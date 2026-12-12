"""Unit tests for tool_call, llm_judge, two-phase VRAM execution, and CLI --judge."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx
from typer.testing import CliRunner

from llmcmp.assertions import AssertionContext, evaluate_assertion
from llmcmp.backends import BackendRequest
from llmcmp.cli import app
from llmcmp.models import (
    BackendKind,
    EvalSuite,
    LlmJudgeAssertion,
    ModelTarget,
    RunResult,
    RunTimings,
    ToolCall,
    ToolCallAssertion,
)
from llmcmp.models import TestCase as EvalCase
from llmcmp.runner import run_suite

runner = CliRunner()


def _ollama_ndjson(content: str) -> bytes:
    frames = [
        {"message": {"role": "assistant", "content": content}, "done": False},
        {
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 10,
            "eval_count": 15,
            "eval_duration": 300_000_000,
        },
    ]
    return "\n".join(json.dumps(f) for f in frames).encode("utf-8") + b"\n"


async def test_tool_call_missing_wrong_name_and_forbid_other_calls() -> None:
    """Verify missing calls, wrong tool name, and forbid_other_calls behavior."""
    spec = ToolCallAssertion(name="get_weather", forbid_other_calls=True)

    no_calls = await evaluate_assertion(spec, RunResult(content="hi", tool_calls=[]))
    assert no_calls.passed is False
    assert "no tool calls" in no_calls.message

    wrong_name = await evaluate_assertion(
        spec,
        RunResult(tool_calls=[ToolCall(name="get_time", arguments={"tz": "UTC"})]),
    )
    assert wrong_name.passed is False
    assert "get_time" in wrong_name.message

    extra_calls = await evaluate_assertion(
        spec,
        RunResult(
            tool_calls=[
                ToolCall(name="get_weather", arguments={"city": "Tokyo"}),
                ToolCall(name="get_time", arguments={"tz": "Asia/Tokyo"}),
            ]
        ),
    )
    assert extra_calls.passed is False
    assert "get_time" in extra_calls.message

    clean = await evaluate_assertion(
        spec,
        RunResult(tool_calls=[ToolCall(name="get_weather", arguments={"city": "Tokyo"})]),
    )
    assert clean.passed is True


async def test_tool_call_parse_error_and_argument_matching() -> None:
    """Verify parse_error failure, nested subset matching, bool-vs-int, and exact_arguments."""
    bad_json = await evaluate_assertion(
        ToolCallAssertion(name="search", arguments={"q": "ai"}),
        RunResult(
            tool_calls=[
                ToolCall(
                    name="search",
                    arguments={},
                    raw_arguments="{bad",
                    parse_error="Invalid JSON",
                )
            ]
        ),
    )
    assert bad_json.passed is False
    assert "Invalid JSON" in bad_json.message

    subset_spec = ToolCallAssertion(
        name="search",
        arguments={"filter": {"active": True, "limit": 10}},
        exact_arguments=False,
    )
    subset_ok = await evaluate_assertion(
        subset_spec,
        RunResult(
            tool_calls=[
                ToolCall(
                    name="search",
                    arguments={"q": "llm", "filter": {"active": True, "limit": 10, "page": 1}},
                )
            ]
        ),
    )
    assert subset_ok.passed is True

    bool_vs_int_fail = await evaluate_assertion(
        subset_spec,
        RunResult(
            tool_calls=[ToolCall(name="search", arguments={"filter": {"active": 1, "limit": 10}})]
        ),
    )
    assert bool_vs_int_fail.passed is False

    exact_spec = ToolCallAssertion(
        name="search",
        arguments={"q": "llm"},
        exact_arguments=True,
    )
    exact_fail_extra = await evaluate_assertion(
        exact_spec,
        RunResult(tool_calls=[ToolCall(name="search", arguments={"q": "llm", "extra": 1})]),
    )
    assert exact_fail_extra.passed is False

    exact_ok = await evaluate_assertion(
        exact_spec,
        RunResult(tool_calls=[ToolCall(name="search", arguments={"q": "llm"})]),
    )
    assert exact_ok.passed is True


async def test_llm_judge_verdict_parsing_and_error_handling() -> None:
    """Verify llm_judge scoring, fenced/prose JSON parsing, and error handling."""
    judge_target = ModelTarget(
        backend=BackendKind.OLLAMA,
        model="judge-7b",
        base_url="http://127.0.0.1:11434",
        alias="judge",
    )
    spec = LlmJudgeAssertion(rubric="Be accurate.", min_score=0.8)
    case = EvalCase(id="j1", prompt="What is 2+2?", assertions=[spec])
    candidate_result = RunResult(content="4")

    missing_judge = await evaluate_assertion(spec, candidate_result)
    assert missing_judge.passed is False
    assert "No judge target configured" in missing_judge.message

    class _FakeJudgeBackend:
        def __init__(self, responses: list[RunResult]) -> None:
            self._responses = responses

        async def warmup(self, target: ModelTarget, timeout_s: float = 60.0) -> RunResult:
            del target, timeout_s
            return RunResult(content=".")

        async def generate(self, target: ModelTarget, request: BackendRequest) -> RunResult:
            del target, request
            return self._responses.pop(0)

    fake_judge = _FakeJudgeBackend(
        [
            RunResult(content='{"score": 0.9, "reason": "Exact answer."}'),
            RunResult(content='```json\n{"score": 0.6, "reason": "Incomplete."}\n```'),
            RunResult(content='Verdict:\n{"score": 0.85, "reason": "Good."}\nThanks!'),
            RunResult(content='{"score": true, "reason": "bad type"}'),
            RunResult(content='{"score": 1.5, "reason": "out of range"}'),
            RunResult(content="not json"),
            RunResult(content="", error="HTTP 503 Unavailable"),
        ]
    )
    ctx = AssertionContext(case=case, judge_target=judge_target, judge_backend=fake_judge)

    res_pass = await evaluate_assertion(spec, candidate_result, ctx)
    assert res_pass.passed is True
    assert res_pass.score == pytest.approx(0.9)

    res_low = await evaluate_assertion(spec, candidate_result, ctx)
    assert res_low.passed is False
    assert res_low.score == pytest.approx(0.6)

    res_prose = await evaluate_assertion(spec, candidate_result, ctx)
    assert res_prose.passed is True
    assert res_prose.score == pytest.approx(0.85)

    for bad_outcome in [
        await evaluate_assertion(spec, candidate_result, ctx),
        await evaluate_assertion(spec, candidate_result, ctx),
        await evaluate_assertion(spec, candidate_result, ctx),
    ]:
        assert bad_outcome.passed is False
        assert bad_outcome.score is None
        assert "invalid verdict" in bad_outcome.message

    res_http_err = await evaluate_assertion(spec, candidate_result, ctx)
    assert res_http_err.passed is False
    assert res_http_err.score is None
    assert "Judge inference error" in res_http_err.message


async def test_runner_two_phase_vram_friendly_judge_execution() -> None:
    """All target inferences finish strictly before the first judge call begins."""
    target = ModelTarget(
        backend=BackendKind.OLLAMA,
        model="candidate-q4",
        base_url="http://127.0.0.1:11434",
        alias="candidate",
    )
    judge_target = ModelTarget(
        backend=BackendKind.OLLAMA,
        model="judge-q8",
        base_url="http://127.0.0.1:11434",
        alias="judge",
    )
    suite = EvalSuite(
        suite="two-phase-judge",
        cases=[
            EvalCase(
                id=f"c{i}",
                prompt=f"prompt-{i}",
                assertions=[LlmJudgeAssertion(rubric="Clear", min_score=0.7)],
            )
            for i in range(3)
        ],
    )

    events: list[tuple[str, str]] = []

    class _TracingBackend:
        def __init__(self, role: str) -> None:
            self.role = role

        async def warmup(self, t: ModelTarget, timeout_s: float = 60.0) -> RunResult:
            del t, timeout_s
            return RunResult(content=".")

        async def generate(self, t: ModelTarget, request: BackendRequest) -> RunResult:
            del t
            events.append((self.role, request.prompt))
            if self.role == "target":
                return RunResult(
                    content=f"answer for {request.prompt}",
                    timings=RunTimings(tokens_per_sec=50.0, ttft_ms=80.0, total_ms=150.0),
                )
            return RunResult(content='{"score": 0.9, "reason": "Solid."}')

    report = await run_suite(
        suite,
        target,
        concurrency=2,
        warmup=False,
        backend=_TracingBackend("target"),
        judge_target=judge_target,
        judge_backend=_TracingBackend("judge"),
    )

    assert report.pass_rate == 1.0
    assert len(events) == 6
    assert [role for role, _ in events[:3]] == ["target", "target", "target"]
    assert [role for role, _ in events[3:]] == ["judge", "judge", "judge"]


def test_cli_judge_preflight_and_override(tmp_path: Path) -> None:
    """CLI exits 2 before HTTP calls when judge is missing, and runs --judge override cleanly."""
    suite_path = tmp_path / "eval.yaml"
    suite_path.write_text(
        "suite: cli-judge-test\n"
        "cases:\n"
        "  - id: j1\n"
        "    prompt: Explain gravity briefly.\n"
        "    assertions:\n"
        "      - type: llm_judge\n"
        "        rubric: Accurate.\n"
        "        min_score: 0.8\n",
        encoding="utf-8",
    )

    # Pre-flight fails with exit code 2 without making any HTTP calls
    with respx.mock(assert_all_called=True):
        missing = runner.invoke(
            app,
            ["run", "ollama:cand-model", "--suite", str(suite_path), "--no-warmup"],
        )
    assert missing.exit_code == 2

    def _route_by_model(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        if model == "cand-model":
            return httpx.Response(200, content=_ollama_ndjson("Gravity attracts mass."))
        if model == "judge-pass":
            return httpx.Response(200, content=_ollama_ndjson('{"score": 0.95, "reason": "Good"}'))
        return httpx.Response(200, content=_ollama_ndjson('{"score": 0.4, "reason": "Weak"}'))

    with respx.mock(assert_all_called=True) as router:
        router.post("http://127.0.0.1:11434/api/chat").mock(side_effect=_route_by_model)

        ok = runner.invoke(
            app,
            [
                "run",
                "ollama:cand-model",
                "--suite",
                str(suite_path),
                "--judge",
                "ollama:judge-pass",
                "--no-warmup",
                "--no-preflight",
            ],
        )
        assert ok.exit_code == 0

        fail = runner.invoke(
            app,
            [
                "run",
                "ollama:cand-model",
                "--suite",
                str(suite_path),
                "--judge",
                "ollama:judge-fail",
                "--no-warmup",
                "--no-preflight",
            ],
        )
        assert fail.exit_code == 1


def test_cli_preflight_aborts_before_inference_on_missing_judge(tmp_path: Path) -> None:
    """Failed preflight (404 on judge model) exits 2 with zero /api/chat calls."""
    suite_path = tmp_path / "eval.yaml"
    suite_path.write_text(
        "suite: cli-preflight-test\n"
        "cases:\n"
        "  - id: j1\n"
        "    prompt: Explain gravity briefly.\n"
        "    assertions:\n"
        "      - type: llm_judge\n"
        "        rubric: Accurate.\n"
        "        min_score: 0.8\n",
        encoding="utf-8",
    )

    def _show_response(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        if model == "cand-model":
            return httpx.Response(200, json={"details": {"quantization_level": "Q4_K_M"}})
        return httpx.Response(404, json={"error": f"model '{model}' not found"})

    with respx.mock(assert_all_called=True) as router:
        show_route = router.post("http://127.0.0.1:11434/api/show").mock(side_effect=_show_response)
        res = runner.invoke(
            app,
            [
                "run",
                "ollama:cand-model",
                "--suite",
                str(suite_path),
                "--judge",
                "ollama:missing-judge",
                "--no-warmup",
            ],
        )

    assert res.exit_code == 2
    assert show_route.call_count == 2
