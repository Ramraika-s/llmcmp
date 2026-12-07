"""Unit tests for quantdiff.assertions (registry, text, schema, perf)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import BaseModel

import quantdiff.assertions.base as assertions_base
from quantdiff.assertions import (
    AssertionContext,
    UnknownAssertionError,
    evaluate_assertion,
    evaluate_case_assertions,
    get_registered_assertions,
    register_assertion,
)
from quantdiff.models import (
    AssertionOutcome,
    ContainsAssertion,
    JsonSchemaAssertion,
    NotContainsAssertion,
    PerformanceAssertion,
    RegexAssertion,
    RunResult,
    RunTimings,
)


class _InvoiceModel(BaseModel):
    invoice_id: str
    amount: float


def test_builtin_assertions_registered_and_duplicate_rejected() -> None:
    """All 7 built-in assertions auto-register on import and reject duplicates."""
    registered = get_registered_assertions()
    assert set(registered) >= {
        "contains",
        "json_schema",
        "llm_judge",
        "not_contains",
        "performance",
        "regex",
        "tool_call",
    }

    with pytest.raises(ValueError, match="already registered"):

        @register_assertion("contains")
        def _duplicate(spec: object, result: RunResult, ctx: AssertionContext) -> AssertionOutcome:
            raise AssertionError("Should never be reached")


async def test_unknown_assertion_raises_unknown_assertion_error() -> None:
    """Unregistered assertion type raises UnknownAssertionError."""
    spec = cast(Any, SimpleNamespace(type="nonexistent_assertion"))
    result = RunResult(content="ok")

    with pytest.raises(UnknownAssertionError, match="nonexistent_assertion"):
        await evaluate_assertion(spec, result)


async def test_custom_async_handler_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Registry supports async assertion handlers cleanly."""
    custom_type = "_test_async_custom"
    monkeypatch.delitem(assertions_base._REGISTRY, custom_type, raising=False)

    @register_assertion(custom_type)
    async def _async_custom_handler(
        spec: Any,
        result: RunResult,
        ctx: AssertionContext,
    ) -> AssertionOutcome:
        del result, ctx
        return AssertionOutcome(assertion_type=spec.type, passed=True, message="async ok")

    try:
        spec = cast(Any, SimpleNamespace(type=custom_type))
        outcome = await evaluate_assertion(spec, RunResult(content=""))
        assert outcome.passed is True
        assert outcome.message == "async ok"
    finally:
        assertions_base._REGISTRY.pop(custom_type, None)


async def test_inference_error_short_circuits_evaluation() -> None:
    """RunResult.error short-circuits all assertions before evaluator logic runs."""
    result = RunResult(
        content="not json at all",
        timings=RunTimings(total_ms=10.0),
        error="HTTP 500 Internal Server Error",
    )
    outcomes = await evaluate_case_assertions(
        [
            JsonSchemaAssertion(schema="missing.py:Nope"),
            PerformanceAssertion(min_tps=50.0),
        ],
        result,
    )

    assert [o.assertion_type for o in outcomes] == ["json_schema", "performance"]
    for outcome in outcomes:
        assert outcome.passed is False
        assert outcome.message == "Inference error: HTTP 500 Internal Server Error"
        assert outcome.details == {"inference_error": "HTTP 500 Internal Server Error"}


async def test_contains_assertion_variants() -> None:
    """Verify match_all, any-match, and case_sensitive behavior for contains."""
    res = RunResult(content="Hello Local AI")

    passed_all = await evaluate_assertion(
        ContainsAssertion(values=["Hello", "AI"], match_all=True, case_sensitive=True),
        res,
    )
    assert passed_all.passed is True

    failed_all = await evaluate_assertion(
        ContainsAssertion(values=["Hello", "Missing"], match_all=True),
        res,
    )
    assert failed_all.passed is False
    assert failed_all.details["missing"] == ["Missing"]

    passed_any = await evaluate_assertion(
        ContainsAssertion(values=["missing", "local"], match_all=False, case_sensitive=False),
        res,
    )
    assert passed_any.passed is True
    assert passed_any.details["matched"] == ["local"]

    failed_case = await evaluate_assertion(
        ContainsAssertion(values=["hello"], match_all=False, case_sensitive=True),
        res,
    )
    assert failed_case.passed is False


async def test_not_contains_assertion() -> None:
    """Verify not_contains passes when clean and lists all matched forbidden phrases."""
    clean = await evaluate_assertion(
        NotContainsAssertion(values=["```json", "Here is"]),
        RunResult(content='{"ok": true}'),
    )
    assert clean.passed is True

    dirty = await evaluate_assertion(
        NotContainsAssertion(values=["```json", "Here is", "other"], case_sensitive=False),
        RunResult(content="here is your output:\n```JSON\n{}\n```"),
    )
    assert dirty.passed is False
    assert dirty.details["found"] == ["```json", "Here is"]
    assert "```json" in dirty.message
    assert "Here is" in dirty.message


async def test_regex_assertion_flags_negate_and_invalid_pattern() -> None:
    """Verify regex matching, flags, negate, and safe handling of invalid patterns."""
    res = RunResult(content="Line 1\nTARGET: value")

    matched = await evaluate_assertion(
        RegexAssertion(pattern="^target:.*$", flags=["ignorecase", "multiline"]),
        res,
    )
    assert matched.passed is True

    dotall_matched = await evaluate_assertion(
        RegexAssertion(pattern="Line 1.*value", flags=["dotall"]),
        res,
    )
    assert dotall_matched.passed is True

    negated_pass = await evaluate_assertion(
        RegexAssertion(pattern="FORBIDDEN", negate=True),
        res,
    )
    assert negated_pass.passed is True

    negated_fail = await evaluate_assertion(
        RegexAssertion(pattern="TARGET", negate=True),
        res,
    )
    assert negated_fail.passed is False

    invalid = await evaluate_assertion(
        RegexAssertion(pattern="[unclosed"),
        res,
    )
    assert invalid.passed is False
    assert "Invalid regex pattern" in invalid.message


async def test_json_schema_raw_pydantic_and_markdown_fences() -> None:
    """Verify json_schema raw JSON, Pydantic validation, fence stripping, and strict prose."""
    valid_raw = await evaluate_assertion(JsonSchemaAssertion(), RunResult(content='{"a": 1}'))
    assert valid_raw.passed is True

    invalid_raw = await evaluate_assertion(JsonSchemaAssertion(), RunResult(content="{bad"))
    assert invalid_raw.passed is False
    assert "Invalid JSON" in invalid_raw.message

    ctx = AssertionContext(schemas={"schemas.py:Invoice": _InvoiceModel})
    valid_model = await evaluate_assertion(
        JsonSchemaAssertion(schema="schemas.py:Invoice"),
        RunResult(content='{"invoice_id": "INV-1", "amount": 99.5}'),
        ctx=ctx,
    )
    assert valid_model.passed is True

    invalid_model = await evaluate_assertion(
        JsonSchemaAssertion(schema="schemas.py:Invoice"),
        RunResult(content='{"invoice_id": "INV-1", "amount": "not-a-float"}'),
        ctx=ctx,
    )
    assert invalid_model.passed is False
    assert "amount:" in invalid_model.message

    fenced = RunResult(content='```json\n{"invoice_id": "INV-2", "amount": 10}\n```')
    fenced_strict = await evaluate_assertion(
        JsonSchemaAssertion(schema="schemas.py:Invoice", strip_markdown_fences=False),
        fenced,
        ctx=ctx,
    )
    assert fenced_strict.passed is False

    fenced_stripped = await evaluate_assertion(
        JsonSchemaAssertion(schema="schemas.py:Invoice", strip_markdown_fences=True),
        fenced,
        ctx=ctx,
    )
    assert fenced_stripped.passed is True

    prose_plus_fence = RunResult(
        content='Here is the JSON:\n```json\n{"invoice_id": "INV-3", "amount": 5}\n```'
    )
    prose_rejected = await evaluate_assertion(
        JsonSchemaAssertion(schema="schemas.py:Invoice", strip_markdown_fences=True),
        prose_plus_fence,
        ctx=ctx,
    )
    assert prose_rejected.passed is False


async def test_performance_assertion_thresholds_and_missing_metrics() -> None:
    """Verify performance passing, simultaneous violations, and missing metric failures."""
    spec = PerformanceAssertion(min_tps=30.0, max_ttft_ms=200.0, max_total_ms=1000.0)

    ok = await evaluate_assertion(
        spec,
        RunResult(
            content="ok",
            timings=RunTimings(
                tokens_per_sec=45.0,
                ttft_ms=120.0,
                total_ms=800.0,
                timing_source="server",
            ),
        ),
    )
    assert ok.passed is True

    multi_fail = await evaluate_assertion(
        spec,
        RunResult(
            content="slow",
            timings=RunTimings(
                tokens_per_sec=12.5,
                ttft_ms=350.0,
                total_ms=1500.0,
                timing_source="client",
            ),
        ),
    )
    assert multi_fail.passed is False
    assert len(multi_fail.details["violations"]) == 3
    assert "min_tps" in multi_fail.message
    assert "max_ttft_ms" in multi_fail.message
    assert "max_total_ms" in multi_fail.message

    missing_metrics = await evaluate_assertion(
        PerformanceAssertion(min_tps=20.0, max_ttft_ms=150.0),
        RunResult(content="unknown", timings=RunTimings(total_ms=50.0)),
    )
    assert missing_metrics.passed is False
    assert len(missing_metrics.details["violations"]) == 2
    assert "tokens_per_sec unavailable" in missing_metrics.message
    assert "ttft_ms unavailable" in missing_metrics.message
