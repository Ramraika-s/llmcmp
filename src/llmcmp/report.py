"""Rich terminal renderers and Markdown/JSON report exporters."""

from __future__ import annotations

import html
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from llmcmp.models import (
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


def _fmt_tps_num(tps: float | None) -> str:
    """Format compact numeric tokens/sec value without unit suffix."""
    return f"{tps:.1f}" if tps is not None else "—"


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
        DiffStatus.REGRESSION: ("▼ REGR", "bold red"),
        DiffStatus.IMPROVEMENT: ("▲ IMPR", "bold green"),
        DiffStatus.UNCHANGED_PASS: ("= PASS", "green"),
        DiffStatus.UNCHANGED_FAIL: ("= FAIL", "yellow"),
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
    out.print(Panel(summary_line, title="llmcmp run", expand=False))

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
    out.print(Panel(header, title="llmcmp compare", expand=False))

    table = Table(show_header=True, header_style="bold")
    table.add_column("Case", no_wrap=True)
    table.add_column("Baseline", no_wrap=True)
    table.add_column("Candidate", no_wrap=True)
    table.add_column("Diff", no_wrap=True)
    table.add_column("TPS (tok/s)", justify="right", no_wrap=True)
    table.add_column("TPS Δ", justify="right", no_wrap=True)
    table.add_column("TTFT Δ", justify="right", no_wrap=True)

    for diff in comparison.case_diffs:
        base_str = _fmt_pass_rate(diff.baseline_pass_rate, comparison.runs_per_case)
        cand_str = _fmt_pass_rate(diff.candidate_pass_rate, comparison.runs_per_case)
        tps_pair = f"{_fmt_tps_num(diff.baseline_tps)} → {_fmt_tps_num(diff.candidate_tps)}"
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
        f"# llmcmp Run Report: `{report.suite}`",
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
        f"# llmcmp Comparison: `{comparison.suite}`",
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


def _esc(text: str) -> str:
    """Escape dynamic text for safe HTML5 interpolation."""
    return html.escape(text, quote=True)


_HTML_CSS = """
:root {
  --bg: #f8fafc;
  --surface: #ffffff;
  --text: #0f172a;
  --muted: #475569;
  --border: #e2e8f0;
  --header-bg: #0f172a;
  --header-text: #f8fafc;
  --pass-bg: #dcfce7;
  --pass-fg: #166534;
  --fail-bg: #fee2e2;
  --fail-fg: #991b1b;
  --warn-bg: #fef9c3;
  --warn-fg: #854d0e;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0b1120;
    --surface: #111827;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --border: #1e293b;
    --header-bg: #020617;
    --header-text: #f8fafc;
    --pass-bg: #052e16;
    --pass-fg: #86efac;
    --fail-bg: #450a0a;
    --fail-fg: #fca5a5;
    --warn-bg: #422006;
    --warn-fg: #fde047;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.5;
}
header {
  background: var(--header-bg);
  color: var(--header-text);
  padding: 1.5rem 2rem;
  border-bottom: 1px solid var(--border);
}
header h1 { margin: 0 0 0.25rem; font-size: 1.35rem; }
header p { margin: 0; color: #94a3b8; font-size: 0.9rem; }
main { max-width: 1120px; margin: 1.5rem auto; padding: 0 1.25rem 2.5rem; }
.cards {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 0.9rem;
  margin-bottom: 1.5rem;
}
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.9rem 1rem;
}
.card .label { font-size: 0.75rem; text-transform: uppercase; color: var(--muted); }
.card .value {
  font-size: 1.15rem;
  font-weight: 600;
  margin-top: 0.25rem;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
.table-wrap {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow-x: auto;
}
table { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
th, td { padding: 0.65rem 0.85rem; text-align: left; border-bottom: 1px solid var(--border); }
th { font-size: 0.78rem; text-transform: uppercase; color: var(--muted); }
td.num, th.num { text-align: right; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
tr:last-child td { border-bottom: none; }
.badge {
  display: inline-block;
  padding: 0.15rem 0.5rem;
  border-radius: 999px;
  font-size: 0.75rem;
  font-weight: 600;
}
.badge-pass { background: var(--pass-bg); color: var(--pass-fg); }
.badge-fail { background: var(--fail-bg); color: var(--fail-fg); }
.badge-warn { background: var(--warn-bg); color: var(--warn-fg); }
.badge-neutral { background: var(--border); color: var(--muted); }
.delta-pos { color: var(--pass-fg); font-weight: 600; }
.delta-neg { color: var(--fail-fg); font-weight: 600; }
.delta-zero { color: var(--muted); }
section.failures { margin-top: 1.5rem; }
details {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.75rem 1rem;
  margin-bottom: 0.65rem;
}
summary { cursor: pointer; font-weight: 600; }
ul.reasons { margin: 0.5rem 0 0; padding-left: 1.25rem; font-size: 0.88rem; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.85em; }
"""


def _html_document(title: str, subtitle: str, body: str) -> str:
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"  <title>{_esc(title)}</title>\n"
        f"  <style>{_HTML_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        "  <header>\n"
        f"    <h1>{_esc(title)}</h1>\n"
        f"    <p>{_esc(subtitle)}</p>\n"
        "  </header>\n"
        f"  <main>\n{body}\n  </main>\n"
        "</body>\n"
        "</html>\n"
    )


def _html_delta_span(text: str, *, favorable: bool | None) -> str:
    if favorable is None:
        cls = "delta-zero"
    elif favorable:
        cls = "delta-pos"
    else:
        cls = "delta-neg"
    return f'<span class="{cls}">{_esc(text)}</span>'


def export_suite_html(report: SuiteRunReport) -> str:
    """Export a self-contained HTML5 report for a SuiteRunReport."""
    cards = (
        '<div class="cards">'
        f'<div class="card"><div class="label">Target</div>'
        f'<div class="value">{_esc(report.target.display_name)}</div></div>'
        f'<div class="card"><div class="label">Runs / Case</div>'
        f'<div class="value">{report.runs_per_case}</div></div>'
        f'<div class="card"><div class="label">Pass Rate</div>'
        f'<div class="value">{report.pass_rate * 100:.1f}%</div></div>'
        f'<div class="card"><div class="label">Median TPS</div>'
        f'<div class="value">{_esc(_fmt_tps(report.median_tps))}</div></div>'
        f'<div class="card"><div class="label">Median TTFT</div>'
        f'<div class="value">{_esc(_fmt_ms(report.median_ttft_ms))}</div></div>'
        "</div>"
    )

    rows: list[str] = []
    failure_blocks: list[str] = []
    for case in report.cases:
        status_label = _fmt_pass_rate(case.pass_rate, report.runs_per_case)
        badge_cls = "badge-pass" if case.passed else "badge-fail"
        failures = _collect_case_failures(case)
        details_text = "; ".join(failures) if failures else "OK"
        rows.append(
            "<tr>"
            f"<td><code>{_esc(case.case_id)}</code></td>"
            f'<td><span class="badge {badge_cls}">{_esc(status_label)}</span></td>'
            f'<td class="num">{_esc(_fmt_tps(case.median_tps))}</td>'
            f'<td class="num">{_esc(_fmt_ms(case.median_ttft_ms))}</td>'
            f'<td class="num">{_esc(_fmt_ms(case.median_total_ms))}</td>'
            f"<td>{_esc(details_text)}</td>"
            "</tr>"
        )
        if failures:
            items = "".join(f"<li><code>{_esc(reason)}</code></li>" for reason in failures)
            failure_blocks.append(
                f"<details open><summary><code>{_esc(case.case_id)}</code></summary>"
                f'<ul class="reasons">{items}</ul></details>'
            )

    table_html = (
        '<div class="table-wrap"><table><thead><tr>'
        '<th>Case</th><th>Status</th><th class="num">TPS</th>'
        '<th class="num">TTFT</th><th class="num">Total</th><th>Details</th>'
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )
    failures_html = (
        f'<section class="failures"><h2>Failures</h2>{"".join(failure_blocks)}</section>'
        if failure_blocks
        else ""
    )
    subtitle = f"Target: {report.target.display_name} · Started: {report.started_at.isoformat()}"
    return _html_document(
        f"llmcmp Run: {report.suite}", subtitle, cards + table_html + failures_html
    )


def export_comparison_html(comparison: ComparisonReport) -> str:
    """Export a self-contained HTML5 report for a ComparisonReport."""
    pass_delta_pct = comparison.pass_rate_delta * 100.0
    tps_fav = (
        None
        if comparison.tps_delta_pct is None or abs(comparison.tps_delta_pct) < 1e-9
        else comparison.tps_delta_pct > 0
    )
    ttft_fav = (
        None
        if comparison.ttft_delta_ms is None or abs(comparison.ttft_delta_ms) < 1e-9
        else comparison.ttft_delta_ms < 0
    )

    tps_delta_html = _html_delta_span(_fmt_pct_delta(comparison.tps_delta_pct), favorable=tps_fav)
    ttft_delta_html = _html_delta_span(_fmt_ms_delta(comparison.ttft_delta_ms), favorable=ttft_fav)

    reg_badge_cls = "badge-fail" if comparison.regressions > 0 else "badge-pass"
    imp_badge_cls = "badge-pass" if comparison.improvements > 0 else "badge-neutral"

    cards = (
        '<div class="cards">'
        f'<div class="card"><div class="label">Baseline</div>'
        f'<div class="value">{_esc(comparison.baseline_target.display_name)} '
        f"({comparison.baseline_pass_rate * 100:.1f}%)</div></div>"
        f'<div class="card"><div class="label">Candidate</div>'
        f'<div class="value">{_esc(comparison.candidate_target.display_name)} '
        f"({comparison.candidate_pass_rate * 100:.1f}%, {pass_delta_pct:+.1f}%)</div></div>"
        f'<div class="card"><div class="label">Regressions / Improvements</div>'
        f'<div class="value"><span class="badge {reg_badge_cls}">'
        f"{comparison.regressions} reg</span> "
        f'<span class="badge {imp_badge_cls}">'
        f"{comparison.improvements} imp</span></div></div>"
        f'<div class="card"><div class="label">Median TPS</div>'
        f'<div class="value">{_esc(_fmt_tps(comparison.candidate_median_tps))} '
        f"({tps_delta_html})</div></div>"
        f'<div class="card"><div class="label">Median TTFT</div>'
        f'<div class="value">{_esc(_fmt_ms(comparison.candidate_median_ttft_ms))} '
        f"({ttft_delta_html})</div></div>"
        "</div>"
    )

    status_badge_map = {
        DiffStatus.REGRESSION: ("REGRESSION", "badge-fail"),
        DiffStatus.IMPROVEMENT: ("IMPROVEMENT", "badge-pass"),
        DiffStatus.UNCHANGED_PASS: ("UNCHANGED PASS", "badge-pass"),
        DiffStatus.UNCHANGED_FAIL: ("UNCHANGED FAIL", "badge-warn"),
    }

    rows: list[str] = []
    failure_blocks: list[str] = []
    for diff in comparison.case_diffs:
        base_str = _fmt_pass_rate(diff.baseline_pass_rate, comparison.runs_per_case)
        cand_str = _fmt_pass_rate(diff.candidate_pass_rate, comparison.runs_per_case)
        diff_label, diff_cls = status_badge_map[diff.status]
        tps_pair = f"{_fmt_tps(diff.baseline_tps)} -> {_fmt_tps(diff.candidate_tps)}"
        row_tps_fav = (
            None
            if diff.tps_delta_pct is None or abs(diff.tps_delta_pct) < 1e-9
            else diff.tps_delta_pct > 0
        )
        row_ttft_fav = (
            None
            if diff.ttft_delta_ms is None or abs(diff.ttft_delta_ms) < 1e-9
            else diff.ttft_delta_ms < 0
        )
        row_tps_cell = _html_delta_span(_fmt_pct_delta(diff.tps_delta_pct), favorable=row_tps_fav)
        row_ttft_cell = _html_delta_span(_fmt_ms_delta(diff.ttft_delta_ms), favorable=row_ttft_fav)
        rows.append(
            "<tr>"
            f"<td><code>{_esc(diff.case_id)}</code></td>"
            f'<td><span class="badge {"badge-pass" if diff.baseline_passed else "badge-fail"}">'
            f"{_esc(base_str)}</span></td>"
            f'<td><span class="badge {"badge-pass" if diff.candidate_passed else "badge-fail"}">'
            f"{_esc(cand_str)}</span></td>"
            f'<td><span class="badge {diff_cls}">{_esc(diff_label)}</span></td>'
            f'<td class="num">{_esc(tps_pair)}</td>'
            f'<td class="num">{row_tps_cell}</td>'
            f'<td class="num">{row_ttft_cell}</td>'
            "</tr>"
        )
        if diff.candidate_failures:
            items = "".join(
                f"<li><code>{_esc(reason)}</code></li>" for reason in diff.candidate_failures
            )
            failure_blocks.append(
                f"<details open><summary><code>{_esc(diff.case_id)}</code></summary>"
                f'<ul class="reasons">{items}</ul></details>'
            )

    table_html = (
        '<div class="table-wrap"><table><thead><tr>'
        "<th>Case</th><th>Baseline</th><th>Candidate</th><th>Diff</th>"
        '<th class="num">TPS (Base -&gt; Cand)</th><th class="num">TPS Δ</th>'
        '<th class="num">TTFT Δ</th>'
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )
    failures_html = (
        f'<section class="failures"><h2>Candidate Failures</h2>{"".join(failure_blocks)}</section>'
        if failure_blocks
        else ""
    )
    subtitle = (
        f"{comparison.baseline_target.display_name} vs "
        f"{comparison.candidate_target.display_name} · Runs/case: {comparison.runs_per_case}"
    )
    return _html_document(
        f"llmcmp Comparison: {comparison.suite}",
        subtitle,
        cards + table_html + failures_html,
    )


def write_report_file(path: Path, content: str) -> Path:
    """Write report content to disk, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


__all__ = [
    "export_comparison_html",
    "export_comparison_markdown",
    "export_report_json",
    "export_suite_html",
    "export_suite_markdown",
    "render_comparison_report",
    "render_suite_report",
    "write_report_file",
]
