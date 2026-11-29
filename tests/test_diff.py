"""Unit tests for quantdiff.diff."""

from __future__ import annotations

import pytest

from quantdiff.diff import compare_reports
from quantdiff.models import (
    AssertionOutcome,
    BackendKind,
    CaseRunResult,
    CaseSummary,
    DiffStatus,
    ModelTarget,
    RunResult,
    SuiteRunReport,
)


def _target(alias: str) -> ModelTarget:
    return ModelTarget(
        backend=BackendKind.LLAMACPP,
        model=f"model-{alias}",
        base_url="http://127.0.0.1:8080",
        alias=alias,
    )


def _case_summary(
    case_id: str,
    *,
    pass_rate: float,
    passed: bool,
    median_tps: float | None = 50.0,
    median_ttft_ms: float | None = 100.0,
    failures: list[tuple[str, str]] | None = None,
) -> CaseSummary:
    outcomes = [
        AssertionOutcome(assertion_type=atype, passed=False, message=msg)
        for atype, msg in (failures or [])
    ]
    if not outcomes:
        outcomes = [AssertionOutcome(assertion_type="contains", passed=passed, message="ok")]
    run = CaseRunResult(
        run_index=0,
        result=RunResult(content=""),
        outcomes=outcomes,
        passed=passed,
    )
    return CaseSummary(
        case_id=case_id,
        runs=[run],
        pass_rate=pass_rate,
        passed=passed,
        median_tps=median_tps,
        median_ttft_ms=median_ttft_ms,
        median_total_ms=200.0,
    )


def test_compare_reports_classifies_all_four_statuses_and_deltas() -> None:
    """Verify all 4 DiffStatus values, TPS/TTFT deltas, and failure deduplication."""
    base_cases = [
        _case_summary(
            "unchanged-pass",
            pass_rate=1.0,
            passed=True,
            median_tps=40.0,
            median_ttft_ms=200.0,
        ),
        _case_summary(
            "unchanged-fail",
            pass_rate=0.0,
            passed=False,
            median_tps=0.0,
            median_ttft_ms=100.0,
            failures=[("contains", "missing foo")],
        ),
        _case_summary(
            "regression",
            pass_rate=0.8,
            passed=False,
            median_tps=50.0,
            median_ttft_ms=100.0,
        ),
        _case_summary(
            "improvement",
            pass_rate=0.0,
            passed=False,
            median_tps=None,
            median_ttft_ms=None,
            failures=[("regex", "did not match")],
        ),
    ]
    cand_cases = [
        _case_summary(
            "unchanged-pass",
            pass_rate=1.0,
            passed=True,
            median_tps=50.0,  # +25.0%
            median_ttft_ms=150.0,  # -50.0ms
        ),
        _case_summary(
            "unchanged-fail",
            pass_rate=0.0,
            passed=False,
            median_tps=40.0,  # baseline was 0.0 -> None
            median_ttft_ms=220.0,  # +120.0ms
            failures=[
                ("json_schema", "Invalid JSON"),
                ("json_schema", "Invalid JSON"),
                ("performance", "too slow"),
            ],
        ),
        _case_summary(
            "regression",
            pass_rate=0.4,  # 0.8 -> 0.4 => REGRESSION
            passed=False,
            median_tps=40.0,  # -20.0%
            median_ttft_ms=220.0,  # +120.0ms
            failures=[("not_contains", "found fence")],
        ),
        _case_summary(
            "improvement",
            pass_rate=1.0,
            passed=True,
            median_tps=60.0,  # baseline was None -> None
            median_ttft_ms=90.0,
        ),
    ]

    baseline = SuiteRunReport(
        suite="s1",
        target=_target("q8"),
        runs_per_case=5,
        cases=base_cases,
        pass_rate=0.25,
        median_tps=40.0,
        median_ttft_ms=100.0,
    )
    candidate = SuiteRunReport(
        suite="s1",
        target=_target("q4"),
        runs_per_case=5,
        cases=cand_cases,
        pass_rate=0.50,
        median_tps=50.0,
        median_ttft_ms=150.0,
    )

    report = compare_reports(baseline, candidate)

    assert report.regressions == 1
    assert report.improvements == 1
    assert report.unchanged_pass == 1
    assert report.unchanged_fail == 1
    assert report.pass_rate_delta == pytest.approx(0.25)
    assert report.tps_delta_pct == pytest.approx(25.0)
    assert report.ttft_delta_ms == pytest.approx(50.0)

    by_id = {d.case_id: d for d in report.case_diffs}
    assert by_id["unchanged-pass"].status == DiffStatus.UNCHANGED_PASS
    assert by_id["unchanged-pass"].tps_delta_pct == pytest.approx(25.0)
    assert by_id["unchanged-pass"].ttft_delta_ms == pytest.approx(-50.0)

    assert by_id["unchanged-fail"].status == DiffStatus.UNCHANGED_FAIL
    assert by_id["unchanged-fail"].tps_delta_pct is None
    assert by_id["unchanged-fail"].ttft_delta_ms == pytest.approx(120.0)
    assert by_id["unchanged-fail"].candidate_failures == [
        "[json_schema] Invalid JSON",
        "[performance] too slow",
    ]

    assert by_id["regression"].status == DiffStatus.REGRESSION
    assert by_id["regression"].tps_delta_pct == pytest.approx(-20.0)
    assert by_id["regression"].ttft_delta_ms == pytest.approx(120.0)
    assert by_id["regression"].candidate_failures == ["[not_contains] found fence"]

    assert by_id["improvement"].status == DiffStatus.IMPROVEMENT
    assert by_id["improvement"].tps_delta_pct is None
    assert by_id["improvement"].ttft_delta_ms is None


def test_compare_reports_rejects_mismatched_suite_or_cases() -> None:
    """Mismatched suite names or case IDs raise ValueError."""
    base = SuiteRunReport(
        suite="suite-a",
        target=_target("q8"),
        cases=[_case_summary("c1", pass_rate=1.0, passed=True)],
        pass_rate=1.0,
    )
    diff_suite = SuiteRunReport(
        suite="suite-b",
        target=_target("q4"),
        cases=[_case_summary("c1", pass_rate=1.0, passed=True)],
        pass_rate=1.0,
    )
    with pytest.raises(ValueError, match="different suites"):
        compare_reports(base, diff_suite)

    diff_cases = SuiteRunReport(
        suite="suite-a",
        target=_target("q4"),
        cases=[_case_summary("c2", pass_rate=1.0, passed=True)],
        pass_rate=1.0,
    )
    with pytest.raises(ValueError, match="mismatched case IDs"):
        compare_reports(base, diff_cases)
