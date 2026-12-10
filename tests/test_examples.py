"""Validation tests for the bundled examples/quant-bench/ benchmark suites."""

from __future__ import annotations

from pathlib import Path

from quantdiff.loader import load_suite, resolve_judge_target, resolve_suite_schemas
from quantdiff.runner import suite_requires_judge

REPO_ROOT = Path(__file__).resolve().parent.parent
QUANT_BENCH_DIR = REPO_ROOT / "examples" / "quant-bench"


def test_quant_bench_core_suite_loads_and_resolves_schemas() -> None:
    """examples/quant-bench/eval.yaml loads 25 cases, all schemas resolve, and needs no judge."""
    suite_path = QUANT_BENCH_DIR / "eval.yaml"
    suite = load_suite(suite_path)

    assert suite.suite == "quant-bench-core"
    assert len(suite.cases) == 25
    assert not suite_requires_judge(suite)

    schemas = resolve_suite_schemas(suite, suite_path)
    assert set(schemas) == {
        "schemas.py:Invoice",
        "schemas.py:SupportTicket",
        "schemas.py:CalendarEvent",
        "schemas.py:SqlQueryResult",
        "schemas.py:ContactRecord",
    }

    assertion_types = {assertion.type for case in suite.cases for assertion in case.assertions}
    assert assertion_types >= {
        "json_schema",
        "tool_call",
        "contains",
        "not_contains",
        "regex",
        "performance",
    }


def test_quant_bench_judge_suite_loads_and_resolves_judge() -> None:
    """examples/quant-bench/eval_judge.yaml loads 5 cases and resolves its judge target."""
    suite_path = QUANT_BENCH_DIR / "eval_judge.yaml"
    suite = load_suite(suite_path)

    assert suite.suite == "quant-bench-judge"
    assert len(suite.cases) == 5
    assert suite_requires_judge(suite)

    judge_target = resolve_judge_target(suite)
    assert judge_target is not None
    assert judge_target.model == "llama3.1:8b"
