"""Rich terminal renderers and Markdown/JSON report exporters."""

from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from quantdiff.models import (
    CaseSummary,
    ComparisonReport,
    DiffStatus,
    SuiteRunReport,
)


def _fmt_pass_rate(rate: float, runs_per_case: int) -> str:
    """Format pass rate as PASS/FAIL for single runs or rounded percentage for multi-run."""
    if runs_per_case <= 1:
        return "PASS" if rate >= 1.0 else "FAIL"
    return f"{round(rate * 100)}%"


def _fmt_tps(tps: float | None) -> str:
    """Format tokens/sec metric."""
    return f"{tps:.1f} tok/s" if tps is not None else "—"


def _fmt_ms(ms: float | None) -> str:
    """Format latency in milliseconds."""
    return f"{ms:.0f} ms" if ms is not None else "—"


def _fmt_pct_delta(delta: float | None) -> str:
    """Format signed percentage delta."""
    return f"{delta:+.1f}%" if delta is not None else "—"


def _fmt_ms_delta(delta: float | None) -> str:
    """Format signed millisecond delta."""
    return f"{delta:+.0f} ms" if delta is not None else "—"


def _collect_case_failures(case: CaseSummary) -> list[str]:
    """Collect deduplicated failure messages for a CaseSummary in declaration order."""
    seen: set[str] = set()
    failures: list[str] = []
    for run in case.runs:
        for outcome in run.outcomes:
            if outcome.passed:
                continue
            entry = f"[{outcome.assertion_type}] {outcome.message}"
            if entry not in seen:
                seen.add(entry)
                failures.append(entry)
    return failures


def _md_escape(text: str) -> str:
    """Escape pipe characters and collapse newlines for Markdown table cells."""
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _styled_tps_delta(delta: float | None) -> Text:
    text = _fmt_pct_delta(delta)
    if delta is None or abs(delta) < 1e-9:
        return Text(text, style="dim")
    return Text(text, style="green" if delta > 0 else "red")


def _styled_ttft_delta(delta: float | None) -> Text:
    text = _fmt_ms_delta(delta)
    if delta is None or abs(delta) < 1e-9:
        return Text(text, style="dim")
    return Text(text, style="green" if delta < 0 else "red")


def _styled_diff_status(status: DiffStatus) -> Text:
    styles = {
        DiffStatus.REGRESSION: ("REGRESSION", "bold red"),
        DiffStatus.IMPROVEMENT: ("IMPROVEMENT", "bold green"),
        DiffStatus.UNCHANGED_PASS: ("UNCHANGED_PASS", "green"),
        DiffStatus.UNCHANGED_FAIL: ("UNCHANGED_FAIL", "yellow"),
    }
    label, style = styles[status]
    return Text(label, style=style)


def render_suite_report(report: SuiteRunReport, *, console: Console | None = None) -> None:
    """Render a SuiteRunReport summary panel and results table using Rich."""
    out = console if console is not None else Console()

    summary_line = (
        f"[bold]Suite:[/bold] {report.suite}  |  "
        f"[bold]Target:[/bold] {report.target.display_name}  |  "
        f"[bold]Runs/case:[/bold] {report.runs_per_case}\n"
        f"[bold]Pass Rate:[/bold] {report.pass_rate * 100:.1f}%  |  "
        f"[bold]Median TPS:[/bold] {_fmt_tps(report.median_tps)}  |  "
        f"[bold]Median TTFT:[/bold] {_fmt_ms(report.median_ttft_ms)}"
    )
    out.print(Panel(summary_line, title="quantdiff run", expand=False))

    table = Table(show_header=True, header_style="bold")
    table.add_column("Case")
    table.add_column("Status")
    table.add_column("TPS", justify="right")
    table.add_column("TTFT", justify="right")
    table.add_column("Total", justify="right")
    table.add_column("Details")

    for case in report.cases:
        status_label = _fmt_pass_rate(case.pass_rate, report.runs_per_case)
        status_text = Text(status_label, style="bold green" if case.passed else "bold red")
        failures = _collect_case_failures(case)
        details = "; ".join(failures) if failures else "OK"
        table.add_row(
            case.case_id,
            status_text,
            _fmt_tps(case.median_tps),
            _fmt_ms(case.median_ttft_ms),
            _fmt_ms(case.median_total_ms),
            Text(details),
        )

    out.print(table)


def render_comparison_report(
    comparison: ComparisonReport,
    *,
    console: Console | None = None,
) -> None:
    """Render a ComparisonReport summary, side-by-side table, and failure breakdown."""
    out = console if console is not None else Console()

    header = (
        f"[bold]Suite:[/bold] {comparison.suite}  |  "
        f"[bold]Runs/case:[/bold] {comparison.runs_per_case}\n"
        f"[bold]Baseline:[/bold] {comparison.baseline_target.display_name} "
        f"({comparison.baseline_pass_rate * 100:.1f}%)  →  "
        f"[bold]Candidate:[/bold] {comparison.candidate_target.display_name} "
        f"({comparison.candidate_pass_rate * 100:.1f}%)\n"
        f"[bold]Regressions:[/bold] {comparison.regressions}  |  "
        f"[bold]Improvements:[/bold] {comparison.improvements}  |  "
        f"[bold]TPS Δ:[/bold] {_fmt_pct_delta(comparison.tps_delta_pct)}  |  "
        f"[bold]TTFT Δ:[/bold] {_fmt_ms_delta(comparison.ttft_delta_ms)}"
    )
    out.print(Panel(header, title="quantdiff compare", expand=False))

    table = Table(show_header=True, header_style="bold")
    table.add_column("Case")
    table.add_column("Baseline")
    table.add_column("Candidate")
    table.add_column("Diff")
    table.add_column("TPS (Base -> Cand)", justify="right")
    table.add_column("TPS Δ", justify="right")
    table.add_column("TTFT Δ", justify="right")

    for diff in comparison.case_diffs:
        base_str = _fmt_pass_rate(diff.baseline_pass_rate, comparison.runs_per_case)
        cand_str = _fmt_pass_rate(diff.candidate_pass_rate, comparison.runs_per_case)
        tps_pair = f"{_fmt_tps(diff.baseline_tps)} -> {_fmt_tps(diff.candidate_tps)}"
        table.add_row(
            diff.case_id,
            Text(base_str, style="green" if diff.baseline_passed else "red"),
            Text(cand_str, style="green" if diff.candidate_passed else "red"),
            _styled_diff_status(diff.status),
            tps_pair,
            _styled_tps_delta(diff.tps_delta_pct),
            _styled_ttft_delta(diff.ttft_delta_ms),
        )

    out.print(table)

    failing_diffs = [d for d in comparison.case_diffs if d.candidate_failures]
    if failing_diffs:
        out.print("\n[bold]Candidate Failures[/bold]")
        for diff in failing_diffs:
            out.print(f"[bold red]• {diff.case_id}[/bold red]")
            for reason in diff.candidate_failures:
                out.print(f"    {reason}", markup=False)


def export_suite_markdown(report: SuiteRunReport) -> str:
    """Export a SuiteRunReport as GitHub-flavored Markdown."""
    lines = [
        f"# quantdiff Run Report: `{report.suite}`",
        "",
        f"- **Target:** `{report.target.display_name}`",
        f"- **Runs per case:** {report.runs_per_case}",
        f"- **Pass rate:** {report.pass_rate * 100:.1f}%",
        f"- **Median TPS:** {_fmt_tps(report.median_tps)}",
        f"- **Median TTFT:** {_fmt_ms(report.median_ttft_ms)}",
        "",
        "| Case | Status | TPS | TTFT | Total | Details |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]

    for case in report.cases:
        status = _fmt_pass_rate(case.pass_rate, report.runs_per_case)
        failures = _collect_case_failures(case)
        details = _md_escape("; ".join(failures)) if failures else "OK"
        lines.append(
            f"| `{_md_escape(case.case_id)}` | {status} | {_fmt_tps(case.median_tps)} | "
            f"{_fmt_ms(case.median_ttft_ms)} | {_fmt_ms(case.median_total_ms)} | {details} |"
        )

    lines.append("")
    return "\n".join(lines)


def export_comparison_markdown(comparison: ComparisonReport) -> str:
    """Export a ComparisonReport as GitHub-flavored Markdown."""
    lines = [
        f"# quantdiff Comparison: `{comparison.suite}`",
        "",
        f"- **Baseline:** `{comparison.baseline_target.display_name}` "
        f"({comparison.baseline_pass_rate * 100:.1f}%)",
        f"- **Candidate:** `{comparison.candidate_target.display_name}` "
        f"({comparison.candidate_pass_rate * 100:.1f}%)",
        f"- **Runs per case:** {comparison.runs_per_case}",
        f"- **Regressions:** {comparison.regressions} | "
        f"**Improvements:** {comparison.improvements}",
        f"- **Median TPS Δ:** {_fmt_pct_delta(comparison.tps_delta_pct)} | "
        f"**Median TTFT Δ:** {_fmt_ms_delta(comparison.ttft_delta_ms)}",
        "",
        "| Case | Baseline | Candidate | Diff | TPS (Base -> Cand) | TPS Δ | TTFT Δ |",
        "| --- | --- | --- | --- | ---: | ---: | ---: |",
    ]

    for diff in comparison.case_diffs:
        base_str = _fmt_pass_rate(diff.baseline_pass_rate, comparison.runs_per_case)
        cand_str = _fmt_pass_rate(diff.candidate_pass_rate, comparison.runs_per_case)
        tps_pair = f"{_fmt_tps(diff.baseline_tps)} -> {_fmt_tps(diff.candidate_tps)}"
        lines.append(
            f"| `{_md_escape(diff.case_id)}` | {base_str} | {cand_str} | "
            f"`{diff.status.value}` | {tps_pair} | "
            f"{_fmt_pct_delta(diff.tps_delta_pct)} | {_fmt_ms_delta(diff.ttft_delta_ms)} |"
        )

    failing_diffs = [d for d in comparison.case_diffs if d.candidate_failures]
    if failing_diffs:
        lines.extend(["", "## Candidate Failures", ""])
        for diff in failing_diffs:
            lines.append(f"- **`{diff.case_id}`**")
            for reason in diff.candidate_failures:
                lines.append(f"  - {reason}")

    lines.append("")
    return "\n".join(lines)


def export_report_json(report: SuiteRunReport | ComparisonReport) -> str:
    """Serialize a SuiteRunReport or ComparisonReport to formatted JSON."""
    return report.model_dump_json(indent=2)


def write_report_file(path: Path, content: str) -> Path:
    """Write report content to disk, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


__all__ = [
    "export_comparison_markdown",
    "export_report_json",
    "export_suite_markdown",
    "render_comparison_report",
    "render_suite_report",
    "write_report_file",
]
