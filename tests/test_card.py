"""Unit tests for llmcmp.card SVG and 2x Retina PNG scorecards."""

from __future__ import annotations

import io
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from PIL import Image

from llmcmp import __version__, card
from llmcmp.card import (
    export_comparison_png,
    export_comparison_svg,
    export_suite_png,
    export_suite_svg,
    format_comparison_headline,
    format_suite_headline,
    write_binary_file,
)
from llmcmp.models import (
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


def _target(alias: str) -> ModelTarget:
    return ModelTarget(
        backend=BackendKind.OLLAMA,
        model=f"qwen2.5:7b-{alias}",
        base_url="http://127.0.0.1:11434",
        alias=alias,
    )


def _sample_suite_report(case_count: int = 2) -> SuiteRunReport:
    cases: list[CaseSummary] = []
    for idx in range(case_count):
        passed = idx % 2 == 0
        cases.append(
            CaseSummary(
                case_id=f"case-{idx:02d}",
                runs=[
                    CaseRunResult(
                        run_index=0,
                        result=RunResult(
                            content="ok" if passed else "bad",
                            timings=RunTimings(
                                tokens_per_sec=16.5 + idx,
                                ttft_ms=138.0 + idx,
                                total_ms=300.0 + idx,
                            ),
                        ),
                        outcomes=[
                            AssertionOutcome(
                                assertion_type="contains",
                                passed=passed,
                                message="ok" if passed else "missing token",
                            )
                        ],
                        passed=passed,
                    )
                ],
                pass_rate=1.0 if passed else 0.0,
                passed=passed,
                median_tps=16.5,
                median_ttft_ms=138.0,
                median_total_ms=300.0,
            )
        )

    passed_total = sum(1 for c in cases if c.passed)
    return SuiteRunReport(
        suite="quant-bench",
        target=_target("q4"),
        runs_per_case=1,
        cases=cases,
        pass_rate=passed_total / len(cases) if cases else 0.0,
        median_tps=16.5,
        median_ttft_ms=138.0,
    )


def _sample_comparison_report(case_count: int = 4) -> ComparisonReport:
    statuses = [
        DiffStatus.UNCHANGED_PASS,
        DiffStatus.REGRESSION,
        DiffStatus.IMPROVEMENT,
        DiffStatus.UNCHANGED_FAIL,
    ]
    diffs: list[CaseDiff] = []
    for idx in range(case_count):
        status = statuses[idx % len(statuses)]
        base_pass = status in {DiffStatus.UNCHANGED_PASS, DiffStatus.REGRESSION}
        cand_pass = status in {DiffStatus.UNCHANGED_PASS, DiffStatus.IMPROVEMENT}
        diffs.append(
            CaseDiff(
                case_id=f"diff-{idx:02d}",
                status=status,
                baseline_passed=base_pass,
                candidate_passed=cand_pass,
                baseline_pass_rate=1.0 if base_pass else 0.0,
                candidate_pass_rate=1.0 if cand_pass else 0.0,
                baseline_tps=10.0,
                candidate_tps=15.7,
                tps_delta_pct=56.8,
                baseline_ttft_ms=140.0,
                candidate_ttft_ms=137.0,
                ttft_delta_ms=-3.0,
                candidate_failures=[] if cand_pass else ["[json_schema] Invalid JSON"],
            )
        )

    regressions = sum(1 for d in diffs if d.status == DiffStatus.REGRESSION)
    improvements = sum(1 for d in diffs if d.status == DiffStatus.IMPROVEMENT)
    return ComparisonReport(
        suite="quant-bench-diff",
        baseline_target=_target("q8"),
        candidate_target=_target("q4"),
        runs_per_case=1,
        case_diffs=diffs,
        baseline_pass_rate=0.5,
        candidate_pass_rate=0.5,
        pass_rate_delta=0.0,
        regressions=regressions,
        improvements=improvements,
        unchanged_pass=sum(1 for d in diffs if d.status == DiffStatus.UNCHANGED_PASS),
        unchanged_fail=sum(1 for d in diffs if d.status == DiffStatus.UNCHANGED_FAIL),
        baseline_median_tps=10.0,
        candidate_median_tps=15.7,
        tps_delta_pct=56.8,
        baseline_median_ttft_ms=140.0,
        candidate_median_ttft_ms=137.0,
        ttft_delta_ms=-3.0,
    )


def test_headline_formatters() -> None:
    """Headlines summarize pass rate / regressions, TPS, and TTFT concisely."""
    suite_report = _sample_suite_report(2)
    assert format_suite_headline(suite_report) == "50.0% pass rate · 16.5 tok/s · 138 ms TTFT"

    comp_report = _sample_comparison_report(4)
    assert format_comparison_headline(comp_report) == "1 regression · +56.8% TPS · -3 ms TTFT"

    zero_reg = comp_report.model_copy(
        update={
            "regressions": 0,
            "pass_rate_delta": -0.08,
            "tps_delta_pct": 12.4,
            "ttft_delta_ms": None,
        }
    )
    assert format_comparison_headline(zero_reg) == "0 regressions · -8.0% pass rate · +12.4% TPS"


def test_svg_exporters_valid_xml_badges_and_footer() -> None:
    """Suite and comparison SVGs parse as valid XML and include badges and version footer."""
    suite_svg = export_suite_svg(_sample_suite_report(2))
    assert suite_svg.startswith("<svg")
    assert suite_svg.endswith("</svg>")
    ET.fromstring(suite_svg)
    assert "quant-bench" in suite_svg
    assert "PASS" in suite_svg
    assert "FAIL" in suite_svg
    assert f"llmcmp v{__version__}" in suite_svg

    comp_svg = export_comparison_svg(_sample_comparison_report(4))
    assert comp_svg.startswith("<svg")
    assert comp_svg.endswith("</svg>")
    ET.fromstring(comp_svg)
    assert "quant-bench-diff" in comp_svg
    for badge in ("REGR", "IMPR", "= PASS", "= FAIL"):
        assert badge in comp_svg
    assert f"llmcmp v{__version__}" in comp_svg


def test_svg_escapes_xss_and_truncates_over_25_rows() -> None:
    """SVG exporters escape dynamic payloads and truncate >25 rows cleanly."""
    xss = "<script>alert(1)</script>"
    escaped = "&lt;script&gt;alert(1)&lt;/script&gt;"

    bad_target = ModelTarget(
        backend=BackendKind.OLLAMA,
        model="m",
        base_url="http://127.0.0.1:11434",
        alias=f"tgt-{xss}",
    )
    suite_30 = _sample_suite_report(30).model_copy(
        update={
            "suite": f"suite-{xss}",
            "target": bad_target,
        }
    )
    first_case = suite_30.cases[0].model_copy(update={"case_id": f"id-{xss}"})
    suite_30 = suite_30.model_copy(update={"cases": [first_case, *suite_30.cases[1:]]})

    suite_svg = export_suite_svg(suite_30)
    ET.fromstring(suite_svg)
    assert "<script" not in suite_svg
    assert escaped in suite_svg
    assert "... and 5 more cases" in suite_svg
    assert "case-25" not in suite_svg

    comp_30 = _sample_comparison_report(30).model_copy(
        update={
            "suite": f"cmp-{xss}",
            "baseline_target": bad_target,
            "candidate_target": bad_target,
        }
    )
    first_diff = comp_30.case_diffs[0].model_copy(update={"case_id": f"diff-{xss}"})
    comp_30 = comp_30.model_copy(update={"case_diffs": [first_diff, *comp_30.case_diffs[1:]]})

    comp_svg = export_comparison_svg(comp_30)
    ET.fromstring(comp_svg)
    assert "<script" not in comp_svg
    assert escaped in comp_svg
    assert "... and 5 more cases" in comp_svg
    assert "diff-25" not in comp_svg


def test_png_exporters_produce_1600px_retina_images(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Suite and comparison PNGs are valid 1600px-wide PNGs, even with >25 rows or fallback font."""
    for data in (
        export_suite_png(_sample_suite_report(4)),
        export_suite_png(_sample_suite_report(30)),
        export_comparison_png(_sample_comparison_report(4)),
        export_comparison_png(_sample_comparison_report(30)),
    ):
        assert data.startswith(b"\x89PNG\r\n\x1a\n")
        with Image.open(io.BytesIO(data)) as img:
            assert img.format == "PNG"
            assert img.width == 1600
            assert img.height > 200

    # Verify fallback to ImageFont.load_default when no system TTF paths exist.
    card._load_font.cache_clear()
    monkeypatch.setattr(card, "_SANS_REGULAR_FONTS", ())
    monkeypatch.setattr(card, "_SANS_BOLD_FONTS", ())
    monkeypatch.setattr(card, "_MONO_REGULAR_FONTS", ())
    monkeypatch.setattr(card, "_MONO_BOLD_FONTS", ())
    try:
        fallback_png = export_comparison_png(_sample_comparison_report(2))
        assert fallback_png.startswith(b"\x89PNG\r\n\x1a\n")
        with Image.open(io.BytesIO(fallback_png)) as img:
            assert img.width == 1600
            assert img.height > 200
    finally:
        card._load_font.cache_clear()

    out_path = tmp_path / "nested" / "card.png"
    written = write_binary_file(out_path, fallback_png)
    assert written == out_path
    assert out_path.read_bytes() == fallback_png
