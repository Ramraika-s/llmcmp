"""Pure, deterministic comparison logic between baseline and candidate reports."""

from __future__ import annotations

from quantdiff.models import (
    CaseDiff,
    CaseSummary,
    ComparisonReport,
    DiffStatus,
    SuiteRunReport,
)


def _pct_delta(baseline: float | None, candidate: float | None) -> float | None:
    """Compute percentage delta `((candidate - baseline) / baseline) * 100` safely."""
    if baseline is None or candidate is None or baseline <= 0.0:
        return None
    return ((candidate - baseline) / baseline) * 100.0


def _ms_delta(baseline: float | None, candidate: float | None) -> float | None:
    """Compute millisecond delta `candidate - baseline` safely."""
    if baseline is None or candidate is None:
        return None
    return candidate - baseline


def _classify_status(
    base_rate: float,
    cand_rate: float,
    base_passed: bool,
    cand_passed: bool,
) -> DiffStatus:
    """Classify per-case regression, improvement, or unchanged status."""
    if cand_rate < base_rate:
        return DiffStatus.REGRESSION
    if cand_rate > base_rate:
        return DiffStatus.IMPROVEMENT
    if base_passed and cand_passed:
        return DiffStatus.UNCHANGED_PASS
    return DiffStatus.UNCHANGED_FAIL


def _collect_failure_reasons(case_summary: CaseSummary) -> list[str]:
    """Collect deduplicated failing assertion messages across runs while preserving order."""
    seen: set[str] = set()
    reasons: list[str] = []
    for run in case_summary.runs:
        for outcome in run.outcomes:
            if outcome.passed:
                continue
            formatted = f"[{outcome.assertion_type}] {outcome.message}"
            if formatted not in seen:
                seen.add(formatted)
                reasons.append(formatted)
    return reasons


def compare_reports(
    baseline: SuiteRunReport,
    candidate: SuiteRunReport,
) -> ComparisonReport:
    """Compare baseline and candidate SuiteRunReports into a ComparisonReport."""
    if baseline.suite != candidate.suite:
        raise ValueError(
            f"Cannot compare different suites: '{baseline.suite}' vs '{candidate.suite}'"
        )

    baseline_ids = {case.case_id for case in baseline.cases}
    candidate_by_id = {case.case_id: case for case in candidate.cases}
    candidate_ids = set(candidate_by_id)

    if baseline_ids != candidate_ids:
        missing_in_candidate = sorted(baseline_ids - candidate_ids)
        extra_in_candidate = sorted(candidate_ids - baseline_ids)
        raise ValueError(
            "Baseline and candidate reports have mismatched case IDs: "
            f"missing_in_candidate={missing_in_candidate}, "
            f"extra_in_candidate={extra_in_candidate}"
        )

    case_diffs: list[CaseDiff] = []
    regressions = 0
    improvements = 0
    unchanged_pass = 0
    unchanged_fail = 0

    for base_case in baseline.cases:
        cand_case = candidate_by_id[base_case.case_id]
        status = _classify_status(
            base_case.pass_rate,
            cand_case.pass_rate,
            base_case.passed,
            cand_case.passed,
        )
        if status == DiffStatus.REGRESSION:
            regressions += 1
        elif status == DiffStatus.IMPROVEMENT:
            improvements += 1
        elif status == DiffStatus.UNCHANGED_PASS:
            unchanged_pass += 1
        else:
            unchanged_fail += 1

        case_diffs.append(
            CaseDiff(
                case_id=base_case.case_id,
                status=status,
                baseline_passed=base_case.passed,
                candidate_passed=cand_case.passed,
                baseline_pass_rate=base_case.pass_rate,
                candidate_pass_rate=cand_case.pass_rate,
                baseline_tps=base_case.median_tps,
                candidate_tps=cand_case.median_tps,
                tps_delta_pct=_pct_delta(base_case.median_tps, cand_case.median_tps),
                baseline_ttft_ms=base_case.median_ttft_ms,
                candidate_ttft_ms=cand_case.median_ttft_ms,
                ttft_delta_ms=_ms_delta(base_case.median_ttft_ms, cand_case.median_ttft_ms),
                baseline_failures=_collect_failure_reasons(base_case),
                candidate_failures=_collect_failure_reasons(cand_case),
            )
        )

    return ComparisonReport(
        suite=baseline.suite,
        baseline_target=baseline.target,
        candidate_target=candidate.target,
        runs_per_case=candidate.runs_per_case,
        case_diffs=case_diffs,
        baseline_pass_rate=baseline.pass_rate,
        candidate_pass_rate=candidate.pass_rate,
        pass_rate_delta=candidate.pass_rate - baseline.pass_rate,
        regressions=regressions,
        improvements=improvements,
        unchanged_pass=unchanged_pass,
        unchanged_fail=unchanged_fail,
        baseline_median_tps=baseline.median_tps,
        candidate_median_tps=candidate.median_tps,
        tps_delta_pct=_pct_delta(baseline.median_tps, candidate.median_tps),
        baseline_median_ttft_ms=baseline.median_ttft_ms,
        candidate_median_ttft_ms=candidate.median_ttft_ms,
        ttft_delta_ms=_ms_delta(baseline.median_ttft_ms, candidate.median_ttft_ms),
    )


__all__ = ["compare_reports"]
