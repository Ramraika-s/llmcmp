"""Unit tests for quantdiff.runner using fake backends and respx."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
import respx

from quantdiff.backends import BackendRequest
from quantdiff.models import (
    BackendKind,
    CaseSummary,
    ContainsAssertion,
    EvalSuite,
    GenerationParams,
    ModelTarget,
    RunResult,
    RunTimings,
)
from quantdiff.models import TestCase as EvalCase
from quantdiff.runner import resolve_case_params, run_comparison, run_suite


def _make_target(alias: str = "local", model: str = "qwen-7b") -> ModelTarget:
    return ModelTarget(
        backend=BackendKind.OPENAI_COMPAT,
        model=model,
        base_url="http://127.0.0.1:1234/v1",
        alias=alias,
    )


def _make_suite(num_cases: int = 2) -> EvalSuite:
    cases = [
        EvalCase(
            id=f"case-{i}",
            prompt=f"prompt-{i}",
            assertions=[ContainsAssertion(values=[f"ok-{i}"])],
        )
        for i in range(num_cases)
    ]
    return EvalSuite(
        suite="runner-suite",
        defaults=GenerationParams(temperature=0.25, max_tokens=256, system_prompt="default sys"),
        cases=cases,
    )


def test_resolve_case_params_merges_only_explicit_fields() -> None:
    """Case params only override explicitly set fields and preserve suite defaults."""
    defaults = GenerationParams(
        temperature=0.4,
        max_tokens=512,
        seed=99,
        system_prompt="suite-sys",
    )
    case_with_partial_params = EvalCase(
        id="c1",
        prompt="hi",
        params=GenerationParams(max_tokens=64),
        assertions=[ContainsAssertion(values=["hi"])],
    )
    merged, sys_prompt = resolve_case_params(defaults, case_with_partial_params)
    assert merged.temperature == 0.4
    assert merged.seed == 99
    assert merged.max_tokens == 64
    assert sys_prompt == "suite-sys"

    case_with_sys_override = EvalCase(
        id="c2",
        prompt="hi",
        system_prompt="case-sys",
        params=GenerationParams(system_prompt="param-sys"),
        assertions=[ContainsAssertion(values=["hi"])],
    )
    _, override_sys = resolve_case_params(defaults, case_with_sys_override)
    assert override_sys == "case-sys"


async def test_run_suite_warmup_and_warmup_failure_resilience() -> None:
    """Warmup runs once when enabled, skips when disabled, and errors do not abort suite."""
    suite = _make_suite(num_cases=1)
    target = _make_target()

    class _FakeBackend:
        def __init__(self, fail_warmup: bool = False) -> None:
            self.warmup_calls = 0
            self.generate_calls = 0
            self.fail_warmup = fail_warmup

        async def warmup(self, target: ModelTarget, timeout_s: float = 60.0) -> RunResult:
            del target, timeout_s
            self.warmup_calls += 1
            if self.fail_warmup:
                raise RuntimeError("transient warmup failure")
            return RunResult(content=".")

        async def generate(self, target: ModelTarget, request: BackendRequest) -> RunResult:
            del target, request
            self.generate_calls += 1
            return RunResult(
                content="ok-0",
                timings=RunTimings(tokens_per_sec=40.0, ttft_ms=50.0, total_ms=100.0),
            )

    b_with_warmup = _FakeBackend(fail_warmup=True)
    report = await run_suite(suite, target, warmup=True, backend=b_with_warmup)
    assert b_with_warmup.warmup_calls == 1
    assert b_with_warmup.generate_calls == 1
    assert report.pass_rate == 1.0

    b_no_warmup = _FakeBackend()
    await run_suite(suite, target, warmup=False, backend=b_no_warmup)
    assert b_no_warmup.warmup_calls == 0
    assert b_no_warmup.generate_calls == 1


async def test_run_suite_semaphore_concurrency_and_order_preservation() -> None:
    """Concurrency cap is respected and output preserves suite.cases order."""
    suite = _make_suite(num_cases=5)
    target = _make_target()
    delays = {
        "prompt-0": 0.05,
        "prompt-1": 0.01,
        "prompt-2": 0.04,
        "prompt-3": 0.01,
        "prompt-4": 0.02,
    }

    class _ConcurrentBackend:
        def __init__(self) -> None:
            self.active = 0
            self.max_active = 0

        async def warmup(self, target: ModelTarget, timeout_s: float = 60.0) -> RunResult:
            del target, timeout_s
            return RunResult(content=".")

        async def generate(self, target: ModelTarget, request: BackendRequest) -> RunResult:
            del target
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            try:
                await asyncio.sleep(delays[request.prompt])
            finally:
                self.active -= 1
            idx = request.prompt.split("-")[1]
            return RunResult(
                content=f"ok-{idx}",
                timings=RunTimings(tokens_per_sec=50.0, ttft_ms=100.0, total_ms=200.0),
            )

    backend = _ConcurrentBackend()
    progress_events: list[tuple[str, int, int]] = []

    def _on_progress(
        cb_target: ModelTarget,
        summary: CaseSummary,
        completed: int,
        total: int,
    ) -> None:
        assert cb_target == target
        progress_events.append((summary.case_id, completed, total))

    report = await run_suite(
        suite,
        target,
        concurrency=2,
        warmup=False,
        backend=backend,
        on_case_complete=_on_progress,
    )

    assert backend.max_active <= 2
    assert [c.case_id for c in report.cases] == [f"case-{i}" for i in range(5)]
    assert len(progress_events) == 5
    assert [event[1] for event in progress_events] == [1, 2, 3, 4, 5]
    assert all(event[2] == 5 for event in progress_events)


async def test_run_suite_multi_run_aggregation() -> None:
    """Multi-run execution aggregates pass_rate, passed, and median timings."""
    suite = _make_suite(num_cases=1)
    target = _make_target()

    class _MultiRunBackend:
        def __init__(self) -> None:
            self._responses = [
                RunResult(
                    content="ok-0",
                    timings=RunTimings(tokens_per_sec=30.0, ttft_ms=100.0, total_ms=300.0),
                ),
                RunResult(
                    content="fail",
                    timings=RunTimings(tokens_per_sec=50.0, ttft_ms=200.0, total_ms=500.0),
                ),
                RunResult(
                    content="ok-0",
                    timings=RunTimings(tokens_per_sec=40.0, ttft_ms=150.0, total_ms=400.0),
                ),
            ]

        async def warmup(self, target: ModelTarget, timeout_s: float = 60.0) -> RunResult:
            del target, timeout_s
            return RunResult(content=".")

        async def generate(self, target: ModelTarget, request: BackendRequest) -> RunResult:
            del target, request
            return self._responses.pop(0)

    report = await run_suite(
        suite,
        target,
        runs_per_case=3,
        warmup=False,
        backend=_MultiRunBackend(),
    )
    case_summary = report.cases[0]
    assert case_summary.pass_rate == pytest.approx(2.0 / 3.0)
    assert case_summary.passed is False
    assert case_summary.median_tps == pytest.approx(40.0)
    assert case_summary.median_ttft_ms == pytest.approx(150.0)
    assert case_summary.median_total_ms == pytest.approx(400.0)
    assert report.pass_rate == 0.0


async def test_run_comparison_runs_baseline_before_candidate_with_shared_client() -> None:
    """run_comparison runs baseline completely before candidate using one shared client."""
    suite = _make_suite(num_cases=2)
    baseline = ModelTarget(
        backend=BackendKind.OPENAI_COMPAT,
        model="base-model",
        base_url="http://127.0.0.1:1234/v1",
        alias="baseline",
    )
    candidate = ModelTarget(
        backend=BackendKind.OPENAI_COMPAT,
        model="cand-model",
        base_url="http://127.0.0.1:1234/v1",
        alias="candidate",
    )

    trace: list[str] = []

    def _make_sse_response(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        model = body["model"]
        prompt = body["messages"][-1]["content"]
        trace.append(f"{model}:{prompt}")
        idx = prompt.split("-")[1]
        chunk = {"choices": [{"delta": {"content": f"ok-{idx}"}, "finish_reason": "stop"}]}
        sse = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
        return httpx.Response(200, content=sse)

    with respx.mock(assert_all_called=True) as router:
        router.post("http://127.0.0.1:1234/v1/chat/completions").mock(
            side_effect=_make_sse_response
        )
        base_report, cand_report = await run_comparison(
            suite,
            baseline,
            candidate,
            warmup=False,
            concurrency=2,
        )

    assert base_report.target == baseline
    assert cand_report.target == candidate
    assert len(trace) == 4
    assert all(entry.startswith("base-model:") for entry in trace[:2])
    assert all(entry.startswith("cand-model:") for entry in trace[2:])


async def test_run_suite_invalid_counts_raise_value_error() -> None:
    """runs_per_case < 1 or concurrency < 1 raises ValueError."""
    suite = _make_suite(num_cases=1)
    target = _make_target()

    with pytest.raises(ValueError, match="runs_per_case"):
        await run_suite(suite, target, runs_per_case=0)

    with pytest.raises(ValueError, match="concurrency"):
        await run_suite(suite, target, concurrency=0)
