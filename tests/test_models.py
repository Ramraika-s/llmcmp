"""Unit tests for quantdiff Pydantic v2 contracts and package metadata."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
from datetime import UTC

import pytest
import yaml
from pydantic import ValidationError

from quantdiff import __version__
from quantdiff.models import (
    AssertionOutcome,
    BackendKind,
    CaseDiff,
    CaseRunResult,
    CaseSummary,
    ComparisonReport,
    ContainsAssertion,
    DiffStatus,
    EvalSuite,
    JsonSchemaAssertion,
    LlmJudgeAssertion,
    ModelTarget,
    NotContainsAssertion,
    PerformanceAssertion,
    RegexAssertion,
    RunResult,
    RunTimings,
    SuiteRunReport,
    ToolCall,
    ToolCallAssertion,
)


def test_parse_full_eval_yaml() -> None:
    """Parse a full eval.yaml configuration with all assertion types, targets, and judge."""
    raw_yaml = r"""
suite: invoice-extraction-regression
defaults:
  temperature: 0.0
  max_tokens: 512
  top_p: 0.95
  seed: 42
  system_prompt: "You are a precise assistant."
  timeout_s: 60.0
targets:
  baseline:
    backend: llamacpp
    model: qwen2.5-7b-instruct-q8_0
    base_url: http://localhost:8080/v1
    alias: qwen-q8
  candidate:
    backend: ollama
    model: qwen2.5:7b-instruct-q4_K_M
    base_url: http://localhost:11434
judge:
  target: baseline
  temperature: 0.0
cases:
  - id: invoice-json
    prompt: "Extract invoice fields as JSON."
    assertions:
      - type: json_schema
        schema: schemas.py:Invoice
        strip_markdown_fences: true
      - type: performance
        min_tps: 25.0
        max_ttft_ms: 500.0
      - type: not_contains
        values: ["```", "sorry"]
        case_sensitive: false
  - id: tool-and-text
    prompt: "Check weather in Tokyo."
    tools:
      - name: get_weather
        description: Fetch current weather
        parameters:
          type: object
          properties:
            city:
              type: string
    assertions:
      - type: tool_call
        name: get_weather
        arguments:
          city: Tokyo
        forbid_other_calls: true
      - type: contains
        values: ["Tokyo"]
      - type: regex
        pattern: '^[A-Za-z0-9\s.,:{}]+$'
        flags: ["multiline"]
      - type: llm_judge
        rubric: "Accurate and concise."
        min_score: 0.85
"""
    data = yaml.safe_load(raw_yaml)
    suite = EvalSuite.model_validate(data)

    assert suite.suite == "invoice-extraction-regression"
    assert suite.defaults.seed == 42
    assert suite.targets["baseline"].backend == BackendKind.LLAMACPP
    assert suite.targets["candidate"].backend == BackendKind.OLLAMA
    assert suite.judge is not None
    assert suite.judge.target == "baseline"
    assert len(suite.cases) == 2

    first_assertions = suite.cases[0].assertions
    assert isinstance(first_assertions[0], JsonSchemaAssertion)
    assert first_assertions[0].schema_ref == "schemas.py:Invoice"
    assert first_assertions[0].strip_markdown_fences is True
    assert isinstance(first_assertions[1], PerformanceAssertion)
    assert first_assertions[1].min_tps == 25.0
    assert isinstance(first_assertions[2], NotContainsAssertion)
    assert first_assertions[2].case_sensitive is False

    second_assertions = suite.cases[1].assertions
    assert isinstance(second_assertions[0], ToolCallAssertion)
    assert second_assertions[0].forbid_other_calls is True
    assert isinstance(second_assertions[1], ContainsAssertion)
    assert isinstance(second_assertions[2], RegexAssertion)
    assert isinstance(second_assertions[3], LlmJudgeAssertion)
    assert second_assertions[3].min_score == 0.85


@pytest.mark.parametrize(
    "payload",
    [
        {
            "suite": "bad-root",
            "unknown_key": 123,
            "cases": [
                {
                    "id": "c1",
                    "prompt": "hi",
                    "assertions": [{"type": "contains", "values": ["hi"]}],
                }
            ],
        },
        {
            "suite": "bad-case",
            "cases": [
                {
                    "id": "c1",
                    "prompt": "hi",
                    "extra_case_key": True,
                    "assertions": [{"type": "contains", "values": ["hi"]}],
                }
            ],
        },
        {
            "suite": "bad-assertion",
            "cases": [
                {
                    "id": "c1",
                    "prompt": "hi",
                    "assertions": [{"type": "contains", "values": ["hi"], "nope": 1}],
                }
            ],
        },
    ],
)
def test_unknown_yaml_keys_raise_validation_error(payload: dict[str, object]) -> None:
    """Reject unknown keys across suite, case, and assertion models."""
    with pytest.raises(ValidationError):
        EvalSuite.model_validate(payload)


def test_duplicate_case_ids_raise_validation_error() -> None:
    """Reject duplicate case IDs in EvalSuite."""
    payload = {
        "suite": "dup-cases",
        "cases": [
            {
                "id": "same-id",
                "prompt": "first",
                "assertions": [{"type": "contains", "values": ["first"]}],
            },
            {
                "id": "same-id",
                "prompt": "second",
                "assertions": [{"type": "contains", "values": ["second"]}],
            },
        ],
    }
    with pytest.raises(ValidationError, match="Duplicate test case id"):
        EvalSuite.model_validate(payload)


def test_performance_assertion_requires_at_least_one_threshold() -> None:
    """PerformanceAssertion() with no thresholds must fail validation."""
    with pytest.raises(ValidationError, match="at least one"):
        PerformanceAssertion()


def test_invalid_assertion_type_raises_validation_error() -> None:
    """Unknown assertion discriminator must fail validation."""
    payload = {
        "suite": "bad-type",
        "cases": [
            {
                "id": "c1",
                "prompt": "hello",
                "assertions": [{"type": "does_not_exist", "values": ["x"]}],
            }
        ],
    }
    with pytest.raises(ValidationError):
        EvalSuite.model_validate(payload)


def test_model_target_display_name() -> None:
    """Verify display_name uses alias when set and falls back to backend:model."""
    without_alias = ModelTarget(
        backend=BackendKind.OPENAI_COMPAT,
        model="llama-3.1-8b",
        base_url="http://localhost:8000/v1",
    )
    with_alias = ModelTarget(
        backend=BackendKind.OLLAMA,
        model="qwen2.5:7b",
        base_url="http://localhost:11434",
        alias="qwen-local",
    )

    assert without_alias.display_name == "openai:llama-3.1-8b"
    assert with_alias.display_name == "qwen-local"


def test_models_are_immutable() -> None:
    """StrictModel subclasses must reject attribute mutation."""
    target = ModelTarget(
        backend=BackendKind.LLAMACPP,
        model="mistral-7b",
        base_url="http://localhost:8080/v1",
    )
    with pytest.raises(ValidationError):
        target.model = "other"  # type: ignore[misc]


def test_execution_and_comparison_contracts() -> None:
    """Verify execution, aggregation, and diff contract construction."""
    target = ModelTarget(
        backend=BackendKind.LLAMACPP,
        model="qwen2.5-7b-q4",
        base_url="http://localhost:8080/v1",
    )
    run_result = RunResult(
        content='{"total": 42}',
        tool_calls=[ToolCall(name="lookup", arguments={"id": 1})],
        timings=RunTimings(
            ttft_ms=120.5,
            total_ms=450.0,
            tokens_per_sec=48.2,
            prompt_tokens=20,
            completion_tokens=16,
            timing_source="server",
        ),
        finish_reason="stop",
    )
    outcome = AssertionOutcome(assertion_type="json_schema", passed=True, message="Valid")
    case_run = CaseRunResult(run_index=0, result=run_result, outcomes=[outcome], passed=True)
    summary = CaseSummary(
        case_id="c1",
        runs=[case_run],
        pass_rate=1.0,
        passed=True,
        median_tps=48.2,
        median_ttft_ms=120.5,
        median_total_ms=450.0,
    )
    report = SuiteRunReport(
        suite="demo",
        target=target,
        cases=[summary],
        pass_rate=1.0,
        median_tps=48.2,
        median_ttft_ms=120.5,
    )
    assert report.started_at.tzinfo == UTC

    case_diff = CaseDiff(
        case_id="c1",
        status=DiffStatus.REGRESSION,
        baseline_passed=True,
        candidate_passed=False,
        baseline_pass_rate=1.0,
        candidate_pass_rate=0.0,
        baseline_tps=50.0,
        candidate_tps=45.0,
        tps_delta_pct=-10.0,
        baseline_ttft_ms=100.0,
        candidate_ttft_ms=130.0,
        ttft_delta_ms=30.0,
        candidate_failures=["json_schema: invalid"],
    )
    comparison = ComparisonReport(
        suite="demo",
        baseline_target=target,
        candidate_target=target,
        case_diffs=[case_diff],
        baseline_pass_rate=1.0,
        candidate_pass_rate=0.0,
        pass_rate_delta=-1.0,
        regressions=1,
    )
    assert comparison.regressions == 1
    assert comparison.case_diffs[0].status == DiffStatus.REGRESSION


def test_package_metadata_license_and_version() -> None:
    """Verify installed package metadata exposes Apache-2.0 and LICENSE/NOTICE files."""
    meta = importlib_metadata.metadata("quantdiff")
    assert meta["Version"] == __version__ == "0.0.1"
    assert meta["License-Expression"] == "Apache-2.0"
    license_files = meta.get_all("License-File") or []
    assert "LICENSE" in license_files
    assert "NOTICE" in license_files
