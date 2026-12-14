"""Social-ready SVG and 2x Retina PNG scorecard exporters for llmcmp."""

from __future__ import annotations

import html
import io
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from llmcmp import __version__
from llmcmp.models import CaseSummary, ComparisonReport, DiffStatus, SuiteRunReport

DEFAULT_MAX_ROWS = 25

_SVG_WIDTH = 800
_PNG_SCALE = 2
_PNG_WIDTH = _SVG_WIDTH * _PNG_SCALE

_BG = "#0f172a"
_SURFACE_DARK = "#111827"
_SURFACE_CARD = "#1e293b"
_BORDER = "#334155"
_DIVIDER = "#1e293b"
_TEXT_PRIMARY = "#f8fafc"
_TEXT_SECONDARY = "#cbd5e1"
_TEXT_MUTED = "#94a3b8"
_TEXT_FOOTER = "#64748b"
_ACCENT = "#38bdf8"

_DELTA_POS = "#4ade80"
_DELTA_NEG = "#f87171"
_DELTA_ZERO = "#94a3b8"

_BADGE_PASS = ("#064e3b", "#6ee7b7", "#065f46")
_BADGE_FAIL = ("#7f1d1d", "#fca5a5", "#991b1b")
_BADGE_WARN = ("#713f12", "#fde047", "#854d0e")
_BADGE_NEUTRAL = ("#1e293b", "#cbd5e1", "#334155")

_FONT_SANS = (
    "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
)
_FONT_MONO = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, 'Liberation Mono', monospace"

_SANS_REGULAR_FONTS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
    "/usr/share/fonts/adwaita-sans-fonts/AdwaitaSans-Regular.ttf",
    "/usr/share/fonts/google-carlito-fonts/Carlito-Regular.ttf",
    "/usr/share/fonts/google-droid-sans-fonts/DroidSans.ttf",
    "/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
)

_SANS_BOLD_FONTS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/google-carlito-fonts/Carlito-Bold.ttf",
    "/usr/share/fonts/google-droid-sans-fonts/DroidSans-Bold.ttf",
    "/usr/share/fonts/adwaita-sans-fonts/AdwaitaSans-Regular.ttf",
    "/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
)

_MONO_REGULAR_FONTS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf",
    "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono.ttf",
    "/usr/share/fonts/adwaita-mono-fonts/AdwaitaMono-Regular.ttf",
    "/usr/share/fonts/google-noto-vf/NotoSansMono[wght].ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
    "C:/Windows/Fonts/consola.ttf",
)

_MONO_BOLD_FONTS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMono-Bold.ttf",
    "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/adwaita-mono-fonts/AdwaitaMono-Bold.ttf",
    "/usr/share/fonts/google-noto-vf/NotoSansMono[wght].ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
    "C:/Windows/Fonts/consolab.ttf",
)

BadgeStyle = tuple[str, str, str]
PillowFont = ImageFont.FreeTypeFont | ImageFont.ImageFont


@dataclass(frozen=True)
class _KpiCard:
    label: str
    value: str
    sublabel: str = ""
    value_color: str = _TEXT_PRIMARY


@dataclass(frozen=True)
class _TableColumn:
    title: str
    x: int
    align: str = "left"


def _esc(text: str) -> str:
    """Escape dynamic text for safe SVG/XML attribute and element interpolation."""
    return html.escape(text, quote=True)


def _truncate_chars(text: str, max_chars: int) -> str:
    """Truncate a raw string before XML escaping so entities are never split."""
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    return text[: max_chars - 3] + "..."


def _fmt_pass_label(rate: float, runs_per_case: int) -> str:
    if runs_per_case <= 1:
        return "PASS" if rate >= 1.0 else "FAIL"
    return f"{round(rate * 100)}%"


def _fmt_tps(tps: float | None) -> str:
    return f"{tps:.1f} tok/s" if tps is not None else "—"


def _fmt_tps_num(tps: float | None) -> str:
    return f"{tps:.1f}" if tps is not None else "—"


def _fmt_ms(ms: float | None) -> str:
    return f"{ms:.0f} ms" if ms is not None else "—"


def _fmt_pct_delta(delta: float | None) -> str:
    return f"{delta:+.1f}%" if delta is not None else "—"


def _fmt_ms_delta(delta: float | None) -> str:
    return f"{delta:+.0f} ms" if delta is not None else "—"


def _tps_delta_color(delta: float | None) -> str:
    if delta is None or abs(delta) < 1e-9:
        return _DELTA_ZERO
    return _DELTA_POS if delta > 0 else _DELTA_NEG


def _ttft_delta_color(delta: float | None) -> str:
    if delta is None or abs(delta) < 1e-9:
        return _DELTA_ZERO
    return _DELTA_POS if delta < 0 else _DELTA_NEG


def _diff_badge(status: DiffStatus) -> tuple[str, BadgeStyle]:
    mapping: dict[DiffStatus, tuple[str, BadgeStyle]] = {
        DiffStatus.REGRESSION: ("REGR", _BADGE_FAIL),
        DiffStatus.IMPROVEMENT: ("IMPR", _BADGE_PASS),
        DiffStatus.UNCHANGED_PASS: ("= PASS", _BADGE_PASS),
        DiffStatus.UNCHANGED_FAIL: ("= FAIL", _BADGE_WARN),
    }
    return mapping[status]


def format_suite_headline(report: SuiteRunReport) -> str:
    """Build a concise single-line verdict for a SuiteRunReport."""
    parts = [f"{report.pass_rate * 100:.1f}% pass rate"]
    if report.median_tps is not None:
        parts.append(f"{report.median_tps:.1f} tok/s")
    if report.median_ttft_ms is not None:
        parts.append(f"{report.median_ttft_ms:.0f} ms TTFT")
    return " · ".join(parts)


def format_comparison_headline(comparison: ComparisonReport) -> str:
    """Build a concise single-line verdict for a ComparisonReport."""
    reg_word = "regression" if comparison.regressions == 1 else "regressions"
    parts = [f"{comparison.regressions} {reg_word}"]
    if abs(comparison.pass_rate_delta) > 1e-9:
        parts.append(f"{comparison.pass_rate_delta * 100:+.1f}% pass rate")
    if comparison.tps_delta_pct is not None:
        parts.append(f"{comparison.tps_delta_pct:+.1f}% TPS")
    if comparison.ttft_delta_ms is not None:
        parts.append(f"{comparison.ttft_delta_ms:+.0f} ms TTFT")
    return " · ".join(parts)


def _suite_kpis(report: SuiteRunReport) -> list[_KpiCard]:
    passed_count = sum(1 for case in report.cases if case.passed)
    total_count = len(report.cases)
    run_word = "run" if report.runs_per_case == 1 else "runs"
    pass_color = _DELTA_POS if report.pass_rate >= 1.0 else _TEXT_PRIMARY
    return [
        _KpiCard(
            label="PASS RATE",
            value=f"{report.pass_rate * 100:.1f}%",
            sublabel=f"{passed_count}/{total_count} passed",
            value_color=pass_color,
        ),
        _KpiCard(
            label="MEDIAN TPS",
            value=_fmt_tps(report.median_tps),
            sublabel="throughput",
        ),
        _KpiCard(
            label="MEDIAN TTFT",
            value=_fmt_ms(report.median_ttft_ms),
            sublabel="time to first token",
        ),
        _KpiCard(
            label="CASES",
            value=str(total_count),
            sublabel=f"{report.runs_per_case} {run_word}/case",
        ),
    ]


def _comparison_kpis(comparison: ComparisonReport) -> list[_KpiCard]:
    reg_color = _DELTA_NEG if comparison.regressions > 0 else _DELTA_POS
    return [
        _KpiCard(
            label="PASS RATE",
            value=f"{comparison.candidate_pass_rate * 100:.1f}%",
            sublabel=(
                f"{comparison.baseline_pass_rate * 100:.1f}% -> "
                f"{comparison.candidate_pass_rate * 100:.1f}%"
            ),
        ),
        _KpiCard(
            label="REGRESSIONS",
            value=str(comparison.regressions),
            sublabel=f"{comparison.improvements} improved",
            value_color=reg_color,
        ),
        _KpiCard(
            label="MEDIAN TPS",
            value=_fmt_tps(comparison.candidate_median_tps),
            sublabel=_fmt_pct_delta(comparison.tps_delta_pct),
            value_color=_tps_delta_color(comparison.tps_delta_pct),
        ),
        _KpiCard(
            label="MEDIAN TTFT",
            value=_fmt_ms(comparison.candidate_median_ttft_ms),
            sublabel=_fmt_ms_delta(comparison.ttft_delta_ms),
            value_color=_ttft_delta_color(comparison.ttft_delta_ms),
        ),
    ]


def _svg_pill(
    x: int,
    y: int,
    width: int,
    height: int,
    text: str,
    badge: BadgeStyle,
    *,
    font_size: int = 11,
) -> str:
    bg, fg, border = badge
    cx = x + width / 2
    cy = y + height / 2 + font_size * 0.35
    return (
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="{height // 2}" '
        f'fill="{bg}" stroke="{border}" stroke-width="1"/>'
        f'<text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" '
        f'font-family="{_FONT_MONO}" font-size="{font_size}" font-weight="700" '
        f'fill="{fg}">{_esc(text)}</text>'
    )


def _svg_card_shell(
    *,
    eyebrow: str,
    title: str,
    subtitle: str,
    headline: str,
    verdict_badge: BadgeStyle,
    kpis: list[_KpiCard],
    columns: list[_TableColumn],
    body_rows: list[str],
    height: int,
) -> str:
    pad_x = 28
    card_w = _SVG_WIDTH - pad_x * 2
    kpi_gap = 12
    kpi_w = (card_w - kpi_gap * 3) // 4
    kpi_y = 132
    kpi_h = 74
    table_y = kpi_y + kpi_h + 18
    header_h = 34
    row_h = 32
    table_h = header_h + max(len(body_rows), 1) * row_h

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_SVG_WIDTH}" height="{height}" '
        f'viewBox="0 0 {_SVG_WIDTH} {height}" role="img" aria-label="{_esc(title)}">',
        f'<rect width="{_SVG_WIDTH}" height="{height}" fill="{_BG}"/>',
        f'<text x="{pad_x}" y="34" font-family="{_FONT_MONO}" font-size="12" '
        f'font-weight="700" fill="{_ACCENT}">{_esc(eyebrow)}</text>',
        f'<text x="{pad_x}" y="62" font-family="{_FONT_SANS}" font-size="24" '
        f'font-weight="700" fill="{_TEXT_PRIMARY}">{_esc(_truncate_chars(title, 52))}</text>',
        f'<text x="{pad_x}" y="84" font-family="{_FONT_MONO}" font-size="12" '
        f'fill="{_TEXT_MUTED}">{_esc(_truncate_chars(subtitle, 88))}</text>',
    ]

    v_bg, v_fg, v_border = verdict_badge
    parts.append(
        f'<rect x="{pad_x}" y="96" width="{card_w}" height="26" rx="6" '
        f'fill="{v_bg}" stroke="{v_border}" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{pad_x + 12}" y="113" font-family="{_FONT_MONO}" font-size="12" '
        f'font-weight="600" fill="{v_fg}">{_esc(_truncate_chars(headline, 86))}</text>'
    )

    for idx, kpi in enumerate(kpis):
        kx = pad_x + idx * (kpi_w + kpi_gap)
        parts.append(
            f'<rect x="{kx}" y="{kpi_y}" width="{kpi_w}" height="{kpi_h}" rx="8" '
            f'fill="{_SURFACE_CARD}" stroke="{_BORDER}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{kx + 14}" y="{kpi_y + 22}" font-family="{_FONT_SANS}" font-size="10" '
            f'font-weight="700" letter-spacing="0.6" fill="{_TEXT_MUTED}">'
            f"{_esc(kpi.label)}</text>"
        )
        parts.append(
            f'<text x="{kx + 14}" y="{kpi_y + 46}" font-family="{_FONT_MONO}" font-size="18" '
            f'font-weight="700" fill="{kpi.value_color}">'
            f"{_esc(_truncate_chars(kpi.value, 16))}</text>"
        )
        if kpi.sublabel:
            parts.append(
                f'<text x="{kx + 14}" y="{kpi_y + 63}" font-family="{_FONT_MONO}" font-size="11" '
                f'fill="{_TEXT_MUTED}">{_esc(_truncate_chars(kpi.sublabel, 22))}</text>'
            )

    parts.append(
        f'<rect x="{pad_x}" y="{table_y}" width="{card_w}" height="{table_h}" rx="8" '
        f'fill="{_SURFACE_DARK}" stroke="{_BORDER}" stroke-width="1"/>'
    )
    parts.append(
        f'<rect x="{pad_x}" y="{table_y}" width="{card_w}" height="{header_h}" rx="8" '
        f'fill="{_SURFACE_CARD}"/>'
    )
    parts.append(
        f'<rect x="{pad_x}" y="{table_y + header_h - 8}" width="{card_w}" height="8" '
        f'fill="{_SURFACE_CARD}"/>'
    )
    parts.append(
        f'<line x1="{pad_x}" y1="{table_y + header_h}" x2="{pad_x + card_w}" '
        f'y2="{table_y + header_h}" stroke="{_BORDER}" stroke-width="1"/>'
    )

    for col in columns:
        anchor = "end" if col.align == "right" else ("middle" if col.align == "center" else "start")
        parts.append(
            f'<text x="{col.x}" y="{table_y + 21}" text-anchor="{anchor}" '
            f'font-family="{_FONT_SANS}" font-size="11" font-weight="700" '
            f'fill="{_TEXT_MUTED}">{_esc(col.title)}</text>'
        )

    parts.extend(body_rows)

    footer_y = height - 18
    parts.append(
        f'<text x="{pad_x}" y="{footer_y}" font-family="{_FONT_MONO}" font-size="11" '
        f'fill="{_TEXT_FOOTER}">{_esc(f"llmcmp v{__version__}")}</text>'
    )
    parts.append(
        f'<text x="{_SVG_WIDTH - pad_x}" y="{footer_y}" text-anchor="end" '
        f'font-family="{_FONT_SANS}" font-size="11" fill="{_TEXT_FOOTER}">'
        "Pytest for Local AI</text>"
    )
    parts.append("</svg>")
    return "".join(parts)


def export_suite_svg(report: SuiteRunReport, *, max_rows: int = DEFAULT_MAX_ROWS) -> str:
    """Export a dark-slate SVG scorecard for a SuiteRunReport."""
    limit = max(0, max_rows)
    visible: list[CaseSummary] = report.cases[:limit]
    overflow = len(report.cases) - len(visible)
    total_rows = max(len(visible) + (1 if overflow > 0 else 0), 1)
    table_y = 224
    header_h = 34
    row_h = 32
    height = table_y + header_h + total_rows * row_h + 44

    columns = [
        _TableColumn("CASE", 44, "left"),
        _TableColumn("STATUS", 390, "center"),
        _TableColumn("TPS", 525, "right"),
        _TableColumn("TTFT", 640, "right"),
        _TableColumn("TOTAL", 756, "right"),
    ]

    rows: list[str] = []
    if not report.cases:
        rows.append(
            f'<text x="400" y="{table_y + header_h + 21}" text-anchor="middle" '
            f'font-family="{_FONT_MONO}" font-size="12" fill="{_TEXT_MUTED}">'
            "No cases recorded</text>"
        )
    else:
        for idx, case in enumerate(visible):
            ry = table_y + header_h + idx * row_h
            if idx > 0:
                rows.append(
                    f'<line x1="28" y1="{ry}" x2="{_SVG_WIDTH - 28}" y2="{ry}" '
                    f'stroke="{_DIVIDER}" stroke-width="1"/>'
                )
            text_y = ry + 20
            status_label = _fmt_pass_label(case.pass_rate, report.runs_per_case)
            badge = _BADGE_PASS if case.passed else _BADGE_FAIL
            rows.append(
                f'<text x="44" y="{text_y}" font-family="{_FONT_MONO}" font-size="12" '
                f'fill="{_TEXT_PRIMARY}">{_esc(_truncate_chars(case.case_id, 34))}</text>'
            )
            rows.append(_svg_pill(356, ry + 6, 68, 20, status_label, badge))
            rows.append(
                f'<text x="525" y="{text_y}" text-anchor="end" font-family="{_FONT_MONO}" '
                f'font-size="12" fill="{_TEXT_SECONDARY}">'
                f"{_esc(_fmt_tps(case.median_tps))}</text>"
            )
            rows.append(
                f'<text x="640" y="{text_y}" text-anchor="end" font-family="{_FONT_MONO}" '
                f'font-size="12" fill="{_TEXT_SECONDARY}">'
                f"{_esc(_fmt_ms(case.median_ttft_ms))}</text>"
            )
            rows.append(
                f'<text x="756" y="{text_y}" text-anchor="end" font-family="{_FONT_MONO}" '
                f'font-size="12" fill="{_TEXT_SECONDARY}">'
                f"{_esc(_fmt_ms(case.median_total_ms))}</text>"
            )

        if overflow > 0:
            ry = table_y + header_h + len(visible) * row_h
            rows.append(
                f'<line x1="28" y1="{ry}" x2="{_SVG_WIDTH - 28}" y2="{ry}" '
                f'stroke="{_DIVIDER}" stroke-width="1"/>'
            )
            rows.append(
                f'<text x="44" y="{ry + 20}" font-family="{_FONT_MONO}" font-size="12" '
                f'fill="{_TEXT_MUTED}">{_esc(f"... and {overflow} more cases")}</text>'
            )

    verdict_badge = _BADGE_PASS if report.pass_rate >= 1.0 else _BADGE_FAIL
    return _svg_card_shell(
        eyebrow="llmcmp run",
        title=report.suite,
        subtitle=f"Target: {report.target.display_name} · Runs/case: {report.runs_per_case}",
        headline=format_suite_headline(report),
        verdict_badge=verdict_badge,
        kpis=_suite_kpis(report),
        columns=columns,
        body_rows=rows,
        height=height,
    )


def export_comparison_svg(
    comparison: ComparisonReport,
    *,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> str:
    """Export a dark-slate SVG scorecard for a ComparisonReport."""
    limit = max(0, max_rows)
    visible = comparison.case_diffs[:limit]
    overflow = len(comparison.case_diffs) - len(visible)
    total_rows = max(len(visible) + (1 if overflow > 0 else 0), 1)
    table_y = 224
    header_h = 34
    row_h = 32
    height = table_y + header_h + total_rows * row_h + 44

    columns = [
        _TableColumn("CASE", 44, "left"),
        _TableColumn("BASE", 290, "center"),
        _TableColumn("CAND", 365, "center"),
        _TableColumn("DIFF", 452, "center"),
        _TableColumn("TPS", 596, "right"),
        _TableColumn("TPS Δ", 676, "right"),
        _TableColumn("TTFT Δ", 756, "right"),
    ]

    rows: list[str] = []
    if not comparison.case_diffs:
        rows.append(
            f'<text x="400" y="{table_y + header_h + 21}" text-anchor="middle" '
            f'font-family="{_FONT_MONO}" font-size="12" fill="{_TEXT_MUTED}">'
            "No cases recorded</text>"
        )
    else:
        for idx, diff in enumerate(visible):
            ry = table_y + header_h + idx * row_h
            if idx > 0:
                rows.append(
                    f'<line x1="28" y1="{ry}" x2="{_SVG_WIDTH - 28}" y2="{ry}" '
                    f'stroke="{_DIVIDER}" stroke-width="1"/>'
                )
            text_y = ry + 20
            base_label = _fmt_pass_label(diff.baseline_pass_rate, comparison.runs_per_case)
            cand_label = _fmt_pass_label(diff.candidate_pass_rate, comparison.runs_per_case)
            diff_label, diff_badge = _diff_badge(diff.status)
            tps_pair = f"{_fmt_tps_num(diff.baseline_tps)} -> {_fmt_tps_num(diff.candidate_tps)}"

            rows.append(
                f'<text x="44" y="{text_y}" font-family="{_FONT_MONO}" font-size="12" '
                f'fill="{_TEXT_PRIMARY}">{_esc(_truncate_chars(diff.case_id, 24))}</text>'
            )
            rows.append(
                _svg_pill(
                    260,
                    ry + 6,
                    60,
                    20,
                    base_label,
                    _BADGE_PASS if diff.baseline_passed else _BADGE_FAIL,
                )
            )
            rows.append(
                _svg_pill(
                    335,
                    ry + 6,
                    60,
                    20,
                    cand_label,
                    _BADGE_PASS if diff.candidate_passed else _BADGE_FAIL,
                )
            )
            rows.append(_svg_pill(414, ry + 6, 76, 20, diff_label, diff_badge))
            rows.append(
                f'<text x="596" y="{text_y}" text-anchor="end" font-family="{_FONT_MONO}" '
                f'font-size="12" fill="{_TEXT_SECONDARY}">{_esc(tps_pair)}</text>'
            )
            rows.append(
                f'<text x="676" y="{text_y}" text-anchor="end" font-family="{_FONT_MONO}" '
                f'font-size="12" font-weight="600" fill="{_tps_delta_color(diff.tps_delta_pct)}">'
                f"{_esc(_fmt_pct_delta(diff.tps_delta_pct))}</text>"
            )
            rows.append(
                f'<text x="756" y="{text_y}" text-anchor="end" font-family="{_FONT_MONO}" '
                f'font-size="12" font-weight="600" fill="{_ttft_delta_color(diff.ttft_delta_ms)}">'
                f"{_esc(_fmt_ms_delta(diff.ttft_delta_ms))}</text>"
            )

        if overflow > 0:
            ry = table_y + header_h + len(visible) * row_h
            rows.append(
                f'<line x1="28" y1="{ry}" x2="{_SVG_WIDTH - 28}" y2="{ry}" '
                f'stroke="{_DIVIDER}" stroke-width="1"/>'
            )
            rows.append(
                f'<text x="44" y="{ry + 20}" font-family="{_FONT_MONO}" font-size="12" '
                f'fill="{_TEXT_MUTED}">{_esc(f"... and {overflow} more cases")}</text>'
            )

    verdict_badge = _BADGE_PASS if comparison.regressions == 0 else _BADGE_FAIL
    subtitle = (
        f"{comparison.baseline_target.display_name}  vs  "
        f"{comparison.candidate_target.display_name} · Runs/case: {comparison.runs_per_case}"
    )
    return _svg_card_shell(
        eyebrow="llmcmp compare",
        title=comparison.suite,
        subtitle=subtitle,
        headline=format_comparison_headline(comparison),
        verdict_badge=verdict_badge,
        kpis=_comparison_kpis(comparison),
        columns=columns,
        body_rows=rows,
        height=height,
    )


@lru_cache(maxsize=64)
def _load_font(size: int, *, mono: bool = False, bold: bool = False) -> PillowFont:
    """Load a cross-platform TrueType font with graceful fallback to Pillow default."""
    if mono:
        candidates = _MONO_BOLD_FONTS if bold else _MONO_REGULAR_FONTS
    else:
        candidates = _SANS_BOLD_FONTS if bold else _SANS_REGULAR_FONTS

    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue

    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: PillowFont) -> float:
    bbox = draw.textbbox((0, 0), text, font=font)
    return float(bbox[2] - bbox[0])


def _fit_text(draw: ImageDraw.ImageDraw, text: str, font: PillowFont, max_width: int) -> str:
    if _text_width(draw, text, font) <= max_width:
        return text
    ellipsis = "..."
    if _text_width(draw, ellipsis, font) > max_width:
        return ""
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _text_width(draw, text[:mid] + ellipsis, font) <= max_width:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + ellipsis


def _draw_aligned_text(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: PillowFont,
    fill: str,
    *,
    align: str = "left",
    anchor_y: str = "lt",
) -> None:
    anchor_x = {"left": "l", "center": "m", "right": "r"}[align]
    draw.text((x, y), text, font=font, fill=fill, anchor=f"{anchor_x}{anchor_y[1]}")


def _draw_png_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    width: int,
    height: int,
    text: str,
    badge: BadgeStyle,
    font: PillowFont,
) -> None:
    bg, fg, border = badge
    draw.rounded_rectangle(
        (x, y, x + width, y + height),
        radius=height // 2,
        fill=bg,
        outline=border,
        width=2,
    )
    draw.text((x + width / 2, y + height / 2), text, font=font, fill=fg, anchor="mm")


def _png_card_shell(
    *,
    eyebrow: str,
    title: str,
    subtitle: str,
    headline: str,
    verdict_badge: BadgeStyle,
    kpis: list[_KpiCard],
    columns: list[_TableColumn],
    row_count: int,
) -> tuple[Image.Image, ImageDraw.ImageDraw, int, int, int]:
    s = _PNG_SCALE
    pad_x = 28 * s
    card_w = _PNG_WIDTH - pad_x * 2
    kpi_gap = 12 * s
    kpi_w = (card_w - kpi_gap * 3) // 4
    kpi_y = 132 * s
    kpi_h = 74 * s
    table_y = kpi_y + kpi_h + 18 * s
    header_h = 34 * s
    row_h = 32 * s
    table_h = header_h + max(row_count, 1) * row_h
    height = table_y + table_h + 44 * s

    image = Image.new("RGB", (_PNG_WIDTH, height), color=_BG)
    draw = ImageDraw.Draw(image)

    f_eyebrow = _load_font(12 * s, mono=True, bold=True)
    f_title = _load_font(24 * s, mono=False, bold=True)
    f_sub = _load_font(12 * s, mono=True, bold=False)
    f_headline = _load_font(12 * s, mono=True, bold=True)
    f_kpi_label = _load_font(10 * s, mono=False, bold=True)
    f_kpi_val = _load_font(18 * s, mono=True, bold=True)
    f_kpi_sub = _load_font(11 * s, mono=True, bold=False)
    f_th = _load_font(11 * s, mono=False, bold=True)
    f_footer = _load_font(11 * s, mono=False, bold=False)
    f_footer_mono = _load_font(11 * s, mono=True, bold=False)

    draw.text((pad_x, 22 * s), eyebrow, font=f_eyebrow, fill=_ACCENT, anchor="lt")
    draw.text(
        (pad_x, 42 * s),
        _fit_text(draw, title, f_title, card_w),
        font=f_title,
        fill=_TEXT_PRIMARY,
        anchor="lt",
    )
    draw.text(
        (pad_x, 72 * s),
        _fit_text(draw, subtitle, f_sub, card_w),
        font=f_sub,
        fill=_TEXT_MUTED,
        anchor="lt",
    )

    v_bg, v_fg, v_border = verdict_badge
    draw.rounded_rectangle(
        (pad_x, 96 * s, pad_x + card_w, 122 * s),
        radius=6 * s,
        fill=v_bg,
        outline=v_border,
        width=2,
    )
    draw.text(
        (pad_x + 12 * s, 109 * s),
        _fit_text(draw, headline, f_headline, card_w - 24 * s),
        font=f_headline,
        fill=v_fg,
        anchor="lm",
    )

    for idx, kpi in enumerate(kpis):
        kx = pad_x + idx * (kpi_w + kpi_gap)
        draw.rounded_rectangle(
            (kx, kpi_y, kx + kpi_w, kpi_y + kpi_h),
            radius=8 * s,
            fill=_SURFACE_CARD,
            outline=_BORDER,
            width=2,
        )
        draw.text((kx + 14 * s, kpi_y + 12 * s), kpi.label, font=f_kpi_label, fill=_TEXT_MUTED)
        draw.text(
            (kx + 14 * s, kpi_y + 28 * s),
            _fit_text(draw, kpi.value, f_kpi_val, kpi_w - 28 * s),
            font=f_kpi_val,
            fill=kpi.value_color,
        )
        if kpi.sublabel:
            draw.text(
                (kx + 14 * s, kpi_y + 52 * s),
                _fit_text(draw, kpi.sublabel, f_kpi_sub, kpi_w - 28 * s),
                font=f_kpi_sub,
                fill=_TEXT_MUTED,
            )

    draw.rounded_rectangle(
        (pad_x, table_y, pad_x + card_w, table_y + table_h),
        radius=8 * s,
        fill=_SURFACE_DARK,
        outline=_BORDER,
        width=2,
    )
    draw.rounded_rectangle(
        (pad_x + 1, table_y + 1, pad_x + card_w - 1, table_y + header_h),
        radius=7 * s,
        fill=_SURFACE_CARD,
    )
    draw.rectangle(
        (pad_x + 1, table_y + header_h - 8 * s, pad_x + card_w - 1, table_y + header_h),
        fill=_SURFACE_CARD,
    )
    draw.line(
        (pad_x, table_y + header_h, pad_x + card_w, table_y + header_h),
        fill=_BORDER,
        width=2,
    )

    for col in columns:
        _draw_aligned_text(
            draw,
            col.x * s,
            table_y + header_h // 2,
            col.title,
            f_th,
            _TEXT_MUTED,
            align=col.align,
            anchor_y="lm",
        )

    footer_y = height - 22 * s
    draw.text(
        (pad_x, footer_y),
        f"llmcmp v{__version__}",
        font=f_footer_mono,
        fill=_TEXT_FOOTER,
        anchor="lm",
    )
    draw.text(
        (_PNG_WIDTH - pad_x, footer_y),
        "Pytest for Local AI",
        font=f_footer,
        fill=_TEXT_FOOTER,
        anchor="rm",
    )

    return image, draw, table_y, header_h, row_h


def _encode_png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def export_suite_png(report: SuiteRunReport, *, max_rows: int = DEFAULT_MAX_ROWS) -> bytes:
    """Render a 2x Retina (1600px wide) PNG scorecard for a SuiteRunReport."""
    s = _PNG_SCALE
    limit = max(0, max_rows)
    visible = report.cases[:limit]
    overflow = len(report.cases) - len(visible)
    row_count = max(len(visible) + (1 if overflow > 0 else 0), 1)

    columns = [
        _TableColumn("CASE", 44, "left"),
        _TableColumn("STATUS", 390, "center"),
        _TableColumn("TPS", 525, "right"),
        _TableColumn("TTFT", 640, "right"),
        _TableColumn("TOTAL", 756, "right"),
    ]
    image, draw, table_y, header_h, row_h = _png_card_shell(
        eyebrow="llmcmp run",
        title=report.suite,
        subtitle=f"Target: {report.target.display_name} · Runs/case: {report.runs_per_case}",
        headline=format_suite_headline(report),
        verdict_badge=_BADGE_PASS if report.pass_rate >= 1.0 else _BADGE_FAIL,
        kpis=_suite_kpis(report),
        columns=columns,
        row_count=row_count,
    )

    f_cell = _load_font(12 * s, mono=True, bold=False)
    f_badge = _load_font(11 * s, mono=True, bold=True)

    if not report.cases:
        _draw_aligned_text(
            draw,
            400 * s,
            table_y + header_h + row_h // 2,
            "No cases recorded",
            f_cell,
            _TEXT_MUTED,
            align="center",
            anchor_y="lm",
        )
    else:
        for idx, case in enumerate(visible):
            ry = table_y + header_h + idx * row_h
            if idx > 0:
                draw.line(
                    (28 * s, ry, (_SVG_WIDTH - 28) * s, ry),
                    fill=_DIVIDER,
                    width=2,
                )
            mid_y = ry + row_h // 2
            status_label = _fmt_pass_label(case.pass_rate, report.runs_per_case)
            badge = _BADGE_PASS if case.passed else _BADGE_FAIL
            draw.text(
                (44 * s, mid_y),
                _fit_text(draw, case.case_id, f_cell, 290 * s),
                font=f_cell,
                fill=_TEXT_PRIMARY,
                anchor="lm",
            )
            _draw_png_pill(draw, 356 * s, ry + 6 * s, 68 * s, 20 * s, status_label, badge, f_badge)
            _draw_aligned_text(
                draw,
                525 * s,
                mid_y,
                _fmt_tps(case.median_tps),
                f_cell,
                _TEXT_SECONDARY,
                align="right",
                anchor_y="lm",
            )
            _draw_aligned_text(
                draw,
                640 * s,
                mid_y,
                _fmt_ms(case.median_ttft_ms),
                f_cell,
                _TEXT_SECONDARY,
                align="right",
                anchor_y="lm",
            )
            _draw_aligned_text(
                draw,
                756 * s,
                mid_y,
                _fmt_ms(case.median_total_ms),
                f_cell,
                _TEXT_SECONDARY,
                align="right",
                anchor_y="lm",
            )

        if overflow > 0:
            ry = table_y + header_h + len(visible) * row_h
            draw.line((28 * s, ry, (_SVG_WIDTH - 28) * s, ry), fill=_DIVIDER, width=2)
            draw.text(
                (44 * s, ry + row_h // 2),
                f"... and {overflow} more cases",
                font=f_cell,
                fill=_TEXT_MUTED,
                anchor="lm",
            )

    return _encode_png(image)


def export_comparison_png(
    comparison: ComparisonReport,
    *,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> bytes:
    """Render a 2x Retina (1600px wide) PNG scorecard for a ComparisonReport."""
    s = _PNG_SCALE
    limit = max(0, max_rows)
    visible = comparison.case_diffs[:limit]
    overflow = len(comparison.case_diffs) - len(visible)
    row_count = max(len(visible) + (1 if overflow > 0 else 0), 1)

    columns = [
        _TableColumn("CASE", 44, "left"),
        _TableColumn("BASE", 290, "center"),
        _TableColumn("CAND", 365, "center"),
        _TableColumn("DIFF", 452, "center"),
        _TableColumn("TPS", 596, "right"),
        _TableColumn("TPS Δ", 676, "right"),
        _TableColumn("TTFT Δ", 756, "right"),
    ]
    subtitle = (
        f"{comparison.baseline_target.display_name}  vs  "
        f"{comparison.candidate_target.display_name} · Runs/case: {comparison.runs_per_case}"
    )
    image, draw, table_y, header_h, row_h = _png_card_shell(
        eyebrow="llmcmp compare",
        title=comparison.suite,
        subtitle=subtitle,
        headline=format_comparison_headline(comparison),
        verdict_badge=_BADGE_PASS if comparison.regressions == 0 else _BADGE_FAIL,
        kpis=_comparison_kpis(comparison),
        columns=columns,
        row_count=row_count,
    )

    f_cell = _load_font(12 * s, mono=True, bold=False)
    f_cell_bold = _load_font(12 * s, mono=True, bold=True)
    f_badge = _load_font(11 * s, mono=True, bold=True)

    if not comparison.case_diffs:
        _draw_aligned_text(
            draw,
            400 * s,
            table_y + header_h + row_h // 2,
            "No cases recorded",
            f_cell,
            _TEXT_MUTED,
            align="center",
            anchor_y="lm",
        )
    else:
        for idx, diff in enumerate(visible):
            ry = table_y + header_h + idx * row_h
            if idx > 0:
                draw.line((28 * s, ry, (_SVG_WIDTH - 28) * s, ry), fill=_DIVIDER, width=2)
            mid_y = ry + row_h // 2
            base_label = _fmt_pass_label(diff.baseline_pass_rate, comparison.runs_per_case)
            cand_label = _fmt_pass_label(diff.candidate_pass_rate, comparison.runs_per_case)
            diff_label, diff_badge = _diff_badge(diff.status)
            tps_pair = f"{_fmt_tps_num(diff.baseline_tps)} -> {_fmt_tps_num(diff.candidate_tps)}"

            draw.text(
                (44 * s, mid_y),
                _fit_text(draw, diff.case_id, f_cell, 200 * s),
                font=f_cell,
                fill=_TEXT_PRIMARY,
                anchor="lm",
            )
            _draw_png_pill(
                draw,
                260 * s,
                ry + 6 * s,
                60 * s,
                20 * s,
                base_label,
                _BADGE_PASS if diff.baseline_passed else _BADGE_FAIL,
                f_badge,
            )
            _draw_png_pill(
                draw,
                335 * s,
                ry + 6 * s,
                60 * s,
                20 * s,
                cand_label,
                _BADGE_PASS if diff.candidate_passed else _BADGE_FAIL,
                f_badge,
            )
            _draw_png_pill(
                draw, 414 * s, ry + 6 * s, 76 * s, 20 * s, diff_label, diff_badge, f_badge
            )
            _draw_aligned_text(
                draw,
                596 * s,
                mid_y,
                tps_pair,
                f_cell,
                _TEXT_SECONDARY,
                align="right",
                anchor_y="lm",
            )
            _draw_aligned_text(
                draw,
                676 * s,
                mid_y,
                _fmt_pct_delta(diff.tps_delta_pct),
                f_cell_bold,
                _tps_delta_color(diff.tps_delta_pct),
                align="right",
                anchor_y="lm",
            )
            _draw_aligned_text(
                draw,
                756 * s,
                mid_y,
                _fmt_ms_delta(diff.ttft_delta_ms),
                f_cell_bold,
                _ttft_delta_color(diff.ttft_delta_ms),
                align="right",
                anchor_y="lm",
            )

        if overflow > 0:
            ry = table_y + header_h + len(visible) * row_h
            draw.line((28 * s, ry, (_SVG_WIDTH - 28) * s, ry), fill=_DIVIDER, width=2)
            draw.text(
                (44 * s, ry + row_h // 2),
                f"... and {overflow} more cases",
                font=f_cell,
                fill=_TEXT_MUTED,
                anchor="lm",
            )

    return _encode_png(image)


def write_binary_file(path: Path, data: bytes) -> Path:
    """Write binary bytes to disk, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


__all__ = [
    "DEFAULT_MAX_ROWS",
    "export_comparison_png",
    "export_comparison_svg",
    "export_suite_png",
    "export_suite_svg",
    "format_comparison_headline",
    "format_suite_headline",
    "write_binary_file",
]
