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
    ModelTarget,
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


def _median(values: Iterable[float | None]) -> float | None:
    """Compute median of non-None float values, returning None if empty."""
    valid = [value for value in values if value is not None]
    if not valid:
        return None
    return float(statistics.median(valid))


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
) -> tuple[int, CaseSummary]:
    """Execute one TestCase `runs_per_case` times and aggregate its CaseSummary."""
    params, system_prompt = resolve_case_params(defaults, case)
    request = BackendRequest(
        prompt=case.prompt,
        system_prompt=system_prompt,
        tools=list(case.tools),
        params=params,
    )
    ctx = AssertionContext(case=case, schemas=schemas)

    async def _single_attempt(run_index: int) -> CaseRunResult:
        async with semaphore:
            run_result = await backend.generate(target, request)
        outcomes = await evaluate_case_assertions(case.assertions, run_result, ctx)
        passed = all(outcome.passed for outcome in outcomes)
        return CaseRunResult(
            run_index=run_index,
            result=run_result,
            outcomes=outcomes,
            passed=passed,
        )

    runs = list(await asyncio.gather(*(_single_attempt(i) for i in range(runs_per_case))))
    pass_rate = sum(1 for run in runs if run.passed) / len(runs)
    passed = all(run.passed for run in runs)
    median_tps = _median(run.result.timings.tokens_per_sec for run in runs)
    median_ttft_ms = _median(run.result.timings.ttft_ms for run in runs)
    median_total_ms = _median(run.result.timings.total_ms for run in runs) or 0.0

    summary = CaseSummary(
        case_id=case.id,
        runs=runs,
        pass_rate=pass_rate,
        passed=passed,
        median_tps=median_tps,
        median_ttft_ms=median_ttft_ms,
        median_total_ms=median_total_ms,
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
    on_case_complete: ProgressCallback | None = None,
) -> SuiteRunReport:
    """Execute an EvalSuite against a single ModelTarget and return SuiteRunReport."""
    if runs_per_case < 1:
        raise ValueError(f"runs_per_case must be >= 1, got {runs_per_case}")
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}")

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

        if warmup:
            with contextlib.suppress(Exception):
                await active_backend.warmup(target)

        semaphore = asyncio.Semaphore(concurrency)
        total_cases = len(suite.cases)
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
                )
            )
            for idx, case in enumerate(suite.cases)
        ]

        ordered_summaries: list[CaseSummary | None] = [None] * total_cases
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
            on_case_complete=on_case_complete,
        )

    return baseline_report, candidate_report


__all__ = [
    "ProgressCallback",
    "resolve_case_params",
    "run_comparison",
    "run_suite",
]
