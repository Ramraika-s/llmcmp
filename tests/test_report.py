"""Unit tests for quantdiff.report."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

from rich.console import Console

from quantdiff.models import (
    AssertionOutcome,
    BackendKind,
    CaseDiff,
    CaseRunResult,
    CaseSummary,
    ComparisonReport,
    DiffStatus,
    ModelTarget,
    RunResult,
    RunTimings,
    SuiteRunReport,
)
from quantdiff.report import (
    export_comparison_html,
    export_comparison_markdown,
    export_report_json,
    export_suite_html,
    export_suite_markdown,
    render_comparison_report,
    render_suite_report,
    write_report_file,
)


def _sample_suite_report() -> SuiteRunReport:
    target = ModelTarget(
        backend=BackendKind.OLLAMA,
        model="qwen2.5:7b-q4",
        base_url="http://127.0.0.1:11434",
        alias="qwen-q4",
    )
    c1 = CaseSummary(
        case_id="case-ok",
        runs=[
            CaseRunResult(
                run_index=0,
                result=RunResult(
                    content="ok",
                    timings=RunTimings(tokens_per_sec=60.0, ttft_ms=100.0, total_ms=250.0),
                ),
                outcomes=[AssertionOutcome(assertion_type="contains", passed=True, message="ok")],
                passed=True,
            )
        ],
        pass_rate=1.0,
        passed=True,
        median_tps=60.0,
        median_ttft_ms=100.0,
        median_total_ms=250.0,
    )
    c2 = CaseSummary(
        case_id="case-fail",
        runs=[
            CaseRunResult(
                run_index=0,
                result=RunResult(
                    content="bad",
                    timings=RunTimings(tokens_per_sec=40.0, ttft_ms=300.0, total_ms=600.0),
                ),
                outcomes=[
                    AssertionOutcome(
                        assertion_type="json_schema",
                        passed=False,
                        message="Invalid JSON",
                    )
                ],
                passed=False,
            )
        ],
        pass_rate=0.0,
        passed=False,
        median_tps=40.0,
        median_ttft_ms=300.0,
        median_total_ms=600.0,
    )
    return SuiteRunReport(
        suite="demo-suite",
        target=target,
        runs_per_case=1,
        cases=[c1, c2],
        pass_rate=0.5,
        median_tps=50.0,
        median_ttft_ms=200.0,
    )


def _sample_comparison_report() -> ComparisonReport:
    base = ModelTarget(
        backend=BackendKind.OLLAMA,
        model="qwen2.5:7b-q8",
        base_url="http://127.0.0.1:11434",
        alias="qwen-q8",
    )
    cand = ModelTarget(
        backend=BackendKind.OLLAMA,
        model="qwen2.5:7b-q4",
        base_url="http://127.0.0.1:11434",
        alias="qwen-q4",
    )
    diffs = [
        CaseDiff(
            case_id="case-fast",
            status=DiffStatus.IMPROVEMENT,
            baseline_passed=False,
            candidate_passed=True,
            baseline_pass_rate=0.0,
            candidate_pass_rate=1.0,
            baseline_tps=40.0,
            candidate_tps=50.0,
            tps_delta_pct=25.0,
            baseline_ttft_ms=150.0,
            candidate_ttft_ms=100.0,
            ttft_delta_ms=-50.0,
        ),
        CaseDiff(
            case_id="case-regressed",
            status=DiffStatus.REGRESSION,
            baseline_passed=True,
            candidate_passed=False,
            baseline_pass_rate=1.0,
            candidate_pass_rate=0.0,
            baseline_tps=50.0,
            candidate_tps=40.0,
            tps_delta_pct=-20.0,
            baseline_ttft_ms=100.0,
            candidate_ttft_ms=220.0,
            ttft_delta_ms=120.0,
            candidate_failures=["[json_schema] Invalid JSON"],
        ),
    ]
    return ComparisonReport(
        suite="demo-suite",
        baseline_target=base,
        candidate_target=cand,
        runs_per_case=1,
        case_diffs=diffs,
        baseline_pass_rate=0.5,
        candidate_pass_rate=0.5,
        pass_rate_delta=0.0,
        regressions=1,
        improvements=1,
        baseline_median_tps=45.0,
        candidate_median_tps=45.0,
        tps_delta_pct=0.0,
        baseline_median_ttft_ms=125.0,
        candidate_median_ttft_ms=160.0,
        ttft_delta_ms=35.0,
    )


def test_render_suite_and_comparison_reports_to_console() -> None:
    """Rich renderers print case IDs, target names, signed deltas, statuses, and failures."""
    suite_buf = StringIO()
    suite_console = Console(file=suite_buf, width=120, force_terminal=False)
    render_suite_report(_sample_suite_report(), console=suite_console)
    suite_out = suite_buf.getvalue()

    assert "demo-suite" in suite_out
    assert "qwen-q4" in suite_out
    assert "case-ok" in suite_out
    assert "case-fail" in suite_out
    assert "Invalid JSON" in suite_out

    comp_buf = StringIO()
    comp_console = Console(file=comp_buf, width=120, force_terminal=False)
    render_comparison_report(_sample_comparison_report(), console=comp_console)
    comp_out = comp_buf.getvalue()

    assert "qwen-q8" in comp_out
    assert "qwen-q4" in comp_out
    assert "case-fast" in comp_out
    assert "case-regressed" in comp_out
    assert "+25.0%" in comp_out
    assert "-50 ms" in comp_out
    assert "IMPROVEMENT" in comp_out
    assert "REGRESSION" in comp_out
    assert "[json_schema] Invalid JSON" in comp_out


def test_markdown_and_json_exporters_and_write_file(tmp_path: Path) -> None:
    """Markdown exporters produce valid tables and JSON round-trips cleanly."""
    suite_report = _sample_suite_report()
    comp_report = _sample_comparison_report()

    suite_md = export_suite_markdown(suite_report)
    assert "| Case | Status | TPS | TTFT | Total | Details |" in suite_md
    assert "`case-fail`" in suite_md
    assert "[json_schema] Invalid JSON" in suite_md

    comp_md = export_comparison_markdown(comp_report)
    assert "| Case | Baseline | Candidate | Diff | TPS (Base -> Cand) | TPS Δ | TTFT Δ |" in comp_md
    assert "`regression`" in comp_md
    assert "+25.0%" in comp_md
    assert "-50 ms" in comp_md
    assert "## Candidate Failures" in comp_md

    suite_json = export_report_json(suite_report)
    assert SuiteRunReport.model_validate_json(suite_json) == suite_report

    comp_json = export_report_json(comp_report)
    assert ComparisonReport.model_validate_json(comp_json) == comp_report

    out_file = tmp_path / "nested" / "diff.md"
    written = write_report_file(out_file, comp_md)
    assert written == out_file
    assert out_file.read_text(encoding="utf-8") == comp_md


def test_html_exporters_are_self_contained_and_escape_xss() -> None:
    """HTML exporters produce standalone HTML5 with no external links and escape XSS payloads."""
    xss_payload = "<script>alert(1)</script>"
    escaped_payload = "&lt;script&gt;alert(1)&lt;/script&gt;"

    bad_target = ModelTarget(
        backend=BackendKind.OLLAMA,
        model="m",
        base_url="http://127.0.0.1:11434",
        alias=f"target-{xss_payload}",
    )
    bad_case = CaseSummary(
        case_id=f"case-{xss_payload}",
        runs=[
            CaseRunResult(
                run_index=0,
                result=RunResult(content=""),
                outcomes=[
                    AssertionOutcome(
                        assertion_type="contains",
                        passed=False,
                        message=f"missing {xss_payload}",
                    )
                ],
                passed=False,
            )
        ],
        pass_rate=0.0,
        passed=False,
        median_tps=10.0,
        median_ttft_ms=50.0,
        median_total_ms=100.0,
    )
    suite_report = SuiteRunReport(
        suite=f"suite-{xss_payload}",
        target=bad_target,
        cases=[bad_case],
        pass_rate=0.0,
        median_tps=10.0,
        median_ttft_ms=50.0,
    )

    suite_html = export_suite_html(suite_report)
    assert suite_html.startswith("<!DOCTYPE html>")
    assert "<link " not in suite_html
    assert "<script" not in suite_html
    assert escaped_payload in suite_html

    comp_report = ComparisonReport(
        suite=f"suite-{xss_payload}",
        baseline_target=bad_target,
        candidate_target=bad_target,
        case_diffs=[
            CaseDiff(
                case_id=f"diff-{xss_payload}",
                status=DiffStatus.REGRESSION,
                baseline_passed=True,
                candidate_passed=False,
                baseline_pass_rate=1.0,
                candidate_pass_rate=0.0,
                baseline_tps=50.0,
                candidate_tps=40.0,
                tps_delta_pct=-20.0,
                baseline_ttft_ms=100.0,
                candidate_ttft_ms=150.0,
                ttft_delta_ms=50.0,
                candidate_failures=[f"[json_schema] {xss_payload}"],
            )
        ],
        baseline_pass_rate=1.0,
        candidate_pass_rate=0.0,
        pass_rate_delta=-1.0,
        regressions=1,
        baseline_median_tps=50.0,
        candidate_median_tps=40.0,
        tps_delta_pct=-20.0,
        baseline_median_ttft_ms=100.0,
        candidate_median_ttft_ms=150.0,
        ttft_delta_ms=50.0,
    )

    comp_html = export_comparison_html(comp_report)
    assert comp_html.startswith("<!DOCTYPE html>")
    assert "<link " not in comp_html
    assert "<script" not in comp_html
    assert escaped_payload in comp_html
    assert "REGRESSION" in comp_html
    assert "-20.0%" in comp_html
    assert "+50 ms" in comp_html
