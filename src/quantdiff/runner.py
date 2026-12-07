"""UI-agnostic async evaluation runner with warmup and semaphore concurrency."""

from __future__ import annotations

import asyncio
import contextlib
import statistics
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime

import httpx
from pydantic import BaseModel

from quantdiff.assertions import AssertionContext, evaluate_case_assertions
from quantdiff.backends import BackendRequest, InferenceBackend, create_backend
from quantdiff.models import (
    CaseRunResult,
    CaseSummary,
    EvalSuite,
    GenerationParams,
    LlmJudgeAssertion,
    ModelTarget,
    RunResult,
    SuiteRunReport,
    TestCase,
)

ProgressCallback = Callable[[ModelTarget, CaseSummary, int, int], None]


def resolve_case_params(
    defaults: GenerationParams,
    case: TestCase,
) -> tuple[GenerationParams, str | None]:
    """Merge explicit per-case GenerationParams onto suite defaults and resolve system prompt."""
    if case.params is not None:
        overrides = {field: getattr(case.params, field) for field in case.params.model_fields_set}
        merged = defaults.model_copy(update=overrides) if overrides else defaults
    else:
        merged = defaults

    effective_system_prompt = (
        case.system_prompt if case.system_prompt is not None else merged.system_prompt
    )
    return merged, effective_system_prompt


def suite_requires_judge(suite: EvalSuite) -> bool:
    """Return True if any test case in `suite` uses an `llm_judge` assertion."""
    return any(
        isinstance(assertion, LlmJudgeAssertion)
        for case in suite.cases
        for assertion in case.assertions
    )


def _median(values: Iterable[float | None]) -> float | None:
    """Compute median of non-None float values, returning None if empty."""
    valid = [value for value in values if value is not None]
    if not valid:
        return None
    return float(statistics.median(valid))


def _build_case_summary(
    case_id: str,
    runs: list[CaseRunResult],
) -> CaseSummary:
    """Aggregate individual CaseRunResults into a CaseSummary."""
    pass_rate = sum(1 for run in runs if run.passed) / len(runs)
    passed = all(run.passed for run in runs)
    median_tps = _median(run.result.timings.tokens_per_sec for run in runs)
    median_ttft_ms = _median(run.result.timings.ttft_ms for run in runs)
    median_total_ms = _median(run.result.timings.total_ms for run in runs) or 0.0
    return CaseSummary(
        case_id=case_id,
        runs=runs,
        pass_rate=pass_rate,
        passed=passed,
        median_tps=median_tps,
        median_ttft_ms=median_ttft_ms,
        median_total_ms=median_total_ms,
    )


async def _infer_case_runs(
    *,
    case: TestCase,
    case_index: int,
    defaults: GenerationParams,
    target: ModelTarget,
    backend: InferenceBackend,
    semaphore: asyncio.Semaphore,
    runs_per_case: int,
) -> tuple[int, list[RunResult]]:
    """Run inference `runs_per_case` times for one case without evaluating assertions."""
    params, system_prompt = resolve_case_params(defaults, case)
    request = BackendRequest(
        prompt=case.prompt,
        system_prompt=system_prompt,
        tools=list(case.tools),
        params=params,
    )

    async def _single_generate() -> RunResult:
        async with semaphore:
            return await backend.generate(target, request)

    results = list(await asyncio.gather(*(_single_generate() for _ in range(runs_per_case))))
    return case_index, results


async def _evaluate_case_runs(
    *,
    case: TestCase,
    raw_results: list[RunResult],
    schemas: Mapping[str, type[BaseModel]],
    judge_target: ModelTarget | None,
    judge_backend: InferenceBackend | None,
    judge_temperature: float,
) -> CaseSummary:
    """Evaluate assertions for all runs of a single TestCase."""
    ctx = AssertionContext(
        case=case,
        schemas=schemas,
        judge_target=judge_target,
        judge_backend=judge_backend,
        judge_temperature=judge_temperature,
    )
    runs: list[CaseRunResult] = []
    for run_index, run_result in enumerate(raw_results):
        outcomes = await evaluate_case_assertions(case.assertions, run_result, ctx)
        runs.append(
            CaseRunResult(
                run_index=run_index,
                result=run_result,
                outcomes=outcomes,
                passed=all(outcome.passed for outcome in outcomes),
            )
        )
    return _build_case_summary(case.id, runs)


async def _run_single_case(
    *,
    case: TestCase,
    case_index: int,
    defaults: GenerationParams,
    target: ModelTarget,
    backend: InferenceBackend,
    semaphore: asyncio.Semaphore,
    schemas: Mapping[str, type[BaseModel]],
    runs_per_case: int,
    judge_target: ModelTarget | None = None,
    judge_backend: InferenceBackend | None = None,
    judge_temperature: float = 0.0,
) -> tuple[int, CaseSummary]:
    """Execute one TestCase `runs_per_case` times and aggregate its CaseSummary."""
    _, raw_results = await _infer_case_runs(
        case=case,
        case_index=case_index,
        defaults=defaults,
        target=target,
        backend=backend,
        semaphore=semaphore,
        runs_per_case=runs_per_case,
    )
    summary = await _evaluate_case_runs(
        case=case,
        raw_results=raw_results,
        schemas=schemas,
        judge_target=judge_target,
        judge_backend=judge_backend,
        judge_temperature=judge_temperature,
    )
    return case_index, summary


async def run_suite(
    suite: EvalSuite,
    target: ModelTarget,
    *,
    client: httpx.AsyncClient | None = None,
    schemas: Mapping[str, type[BaseModel]] | None = None,
    runs_per_case: int = 1,
    concurrency: int = 1,
    warmup: bool = True,
    backend: InferenceBackend | None = None,
    judge_target: ModelTarget | None = None,
    judge_temperature: float = 0.0,
    judge_backend: InferenceBackend | None = None,
    on_case_complete: ProgressCallback | None = None,
) -> SuiteRunReport:
    """Execute an EvalSuite against a single ModelTarget and return SuiteRunReport."""
    if runs_per_case < 1:
        raise ValueError(f"runs_per_case must be >= 1, got {runs_per_case}")
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}")

    requires_judge = suite_requires_judge(suite)
    if requires_judge and judge_target is None:
        raise ValueError("Suite contains llm_judge assertions but no judge_target was provided.")

    started_at = datetime.now(UTC)
    schema_map = schemas if schemas is not None else {}

    async with contextlib.AsyncExitStack() as stack:
        if client is None:
            active_client = await stack.enter_async_context(httpx.AsyncClient())
        else:
            active_client = client

        active_backend = (
            backend if backend is not None else create_backend(target.backend, active_client)
        )
        active_judge_backend = (
            judge_backend
            if judge_backend is not None
            else (create_backend(judge_target.backend, active_client) if judge_target else None)
        )

        if warmup:
            with contextlib.suppress(Exception):
                await active_backend.warmup(target)

        semaphore = asyncio.Semaphore(concurrency)
        total_cases = len(suite.cases)
        ordered_summaries: list[CaseSummary | None] = [None] * total_cases

        if requires_judge and judge_target != target:
            # Phase 1: run all target inferences first while target stays loaded in VRAM.
            infer_tasks = [
                asyncio.create_task(
                    _infer_case_runs(
                        case=case,
                        case_index=idx,
                        defaults=suite.defaults,
                        target=target,
                        backend=active_backend,
                        semaphore=semaphore,
                        runs_per_case=runs_per_case,
                    )
                )
                for idx, case in enumerate(suite.cases)
            ]
            raw_by_case: list[list[RunResult] | None] = [None] * total_cases
            for finished in asyncio.as_completed(infer_tasks):
                case_index, raw_results = await finished
                raw_by_case[case_index] = raw_results

            # Phase 2: evaluate all assertions (including judge) in case order.
            for idx, case in enumerate(suite.cases):
                raw_results = raw_by_case[idx]
                assert raw_results is not None
                summary = await _evaluate_case_runs(
                    case=case,
                    raw_results=raw_results,
                    schemas=schema_map,
                    judge_target=judge_target,
                    judge_backend=active_judge_backend,
                    judge_temperature=judge_temperature,
                )
                ordered_summaries[idx] = summary
                if on_case_complete is not None:
                    on_case_complete(target, summary, idx + 1, total_cases)
        else:
            tasks = [
                asyncio.create_task(
                    _run_single_case(
                        case=case,
                        case_index=idx,
                        defaults=suite.defaults,
                        target=target,
                        backend=active_backend,
                        semaphore=semaphore,
                        schemas=schema_map,
                        runs_per_case=runs_per_case,
                        judge_target=judge_target,
                        judge_backend=active_judge_backend,
                        judge_temperature=judge_temperature,
                    )
                )
                for idx, case in enumerate(suite.cases)
            ]

            for completed_count, finished in enumerate(asyncio.as_completed(tasks), start=1):
                case_index, summary = await finished
                ordered_summaries[case_index] = summary
                if on_case_complete is not None:
                    on_case_complete(target, summary, completed_count, total_cases)

    case_summaries = [summary for summary in ordered_summaries if summary is not None]
    suite_pass_rate = sum(1 for c in case_summaries if c.passed) / len(case_summaries)
    suite_median_tps = _median(c.median_tps for c in case_summaries)
    suite_median_ttft_ms = _median(c.median_ttft_ms for c in case_summaries)

    return SuiteRunReport(
        suite=suite.suite,
        target=target,
        runs_per_case=runs_per_case,
        started_at=started_at,
        cases=case_summaries,
        pass_rate=suite_pass_rate,
        median_tps=suite_median_tps,
        median_ttft_ms=suite_median_ttft_ms,
    )


async def run_comparison(
    suite: EvalSuite,
    baseline: ModelTarget,
    candidate: ModelTarget,
    *,
    client: httpx.AsyncClient | None = None,
    schemas: Mapping[str, type[BaseModel]] | None = None,
    runs_per_case: int = 1,
    concurrency: int = 1,
    warmup: bool = True,
    baseline_backend: InferenceBackend | None = None,
    candidate_backend: InferenceBackend | None = None,
    judge_target: ModelTarget | None = None,
    judge_temperature: float = 0.0,
    judge_backend: InferenceBackend | None = None,
    on_case_complete: ProgressCallback | None = None,
) -> tuple[SuiteRunReport, SuiteRunReport]:
    """Run baseline completely first, then candidate second, sharing one HTTP client."""
    async with contextlib.AsyncExitStack() as stack:
        if client is None:
            active_client = await stack.enter_async_context(httpx.AsyncClient())
        else:
            active_client = client

        baseline_report = await run_suite(
            suite,
            baseline,
            client=active_client,
            schemas=schemas,
            runs_per_case=runs_per_case,
            concurrency=concurrency,
            warmup=warmup,
            backend=baseline_backend,
            judge_target=judge_target,
            judge_temperature=judge_temperature,
            judge_backend=judge_backend,
            on_case_complete=on_case_complete,
        )
        candidate_report = await run_suite(
            suite,
            candidate,
            client=active_client,
            schemas=schemas,
            runs_per_case=runs_per_case,
            concurrency=concurrency,
            warmup=warmup,
            backend=candidate_backend,
            judge_target=judge_target,
            judge_temperature=judge_temperature,
            judge_backend=judge_backend,
            on_case_complete=on_case_complete,
        )

    return baseline_report, candidate_report


__all__ = [
    "ProgressCallback",
    "resolve_case_params",
    "run_comparison",
    "run_suite",
    "suite_requires_judge",
]
