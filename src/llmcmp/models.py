"""Immutable Pydantic v2 data contracts for llmcmp."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    """Base model enforcing immutability and strict schema validation."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        populate_by_name=True,
    )


class BackendKind(StrEnum):
    """Supported LLM inference backend types."""

    OPENAI_COMPAT = "openai"
    LLAMACPP = "llamacpp"
    OLLAMA = "ollama"


class ModelTarget(StrictModel):
    """Connection and model specification for an inference target."""

    backend: BackendKind
    model: str = Field(min_length=1)
    base_url: str = Field(min_length=1)
    alias: str | None = None
    api_key: str | None = None

    @property
    def display_name(self) -> str:
        """Return the human-readable target name."""
        return self.alias or f"{self.backend.value}:{self.model}"


class GenerationParams(StrictModel):
    """Sampling and runtime generation parameters."""

    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    seed: int | None = None
    system_prompt: str | None = None
    timeout_s: float = Field(default=120.0, gt=0.0)


class JudgeConfig(StrictModel):
    """Configuration for LLM-as-a-judge evaluations."""

    target: str | ModelTarget
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)


class ToolDefinition(StrictModel):
    """OpenAI-compatible tool/function schema definition."""

    name: str = Field(min_length=1)
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)


class JsonSchemaAssertion(StrictModel):
    """Validate response JSON against a Pydantic schema or valid JSON structure."""

    type: Literal["json_schema"] = "json_schema"
    schema_ref: str | None = Field(default=None, alias="schema")
    strip_markdown_fences: bool = False


class PerformanceAssertion(StrictModel):
    """Validate throughput and latency thresholds."""

    type: Literal["performance"] = "performance"
    min_tps: float | None = Field(default=None, gt=0.0)
    max_ttft_ms: float | None = Field(default=None, gt=0.0)
    max_total_ms: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def _require_at_least_one_threshold(self) -> Self:
        if self.min_tps is None and self.max_ttft_ms is None and self.max_total_ms is None:
            raise ValueError(
                "PerformanceAssertion requires at least one of "
                "min_tps, max_ttft_ms, or max_total_ms"
            )
        return self


class ContainsAssertion(StrictModel):
    """Assert that response text contains expected substring(s)."""

    type: Literal["contains"] = "contains"
    values: list[str] = Field(min_length=1)
    match_all: bool = True
    case_sensitive: bool = True


class NotContainsAssertion(StrictModel):
    """Assert that response text does not contain forbidden substring(s)."""

    type: Literal["not_contains"] = "not_contains"
    values: list[str] = Field(min_length=1)
    case_sensitive: bool = True


class RegexAssertion(StrictModel):
    """Assert that response text matches (or does not match) a regular expression."""

    type: Literal["regex"] = "regex"
    pattern: str = Field(min_length=1)
    flags: list[Literal["ignorecase", "multiline", "dotall"]] = Field(default_factory=list)
    negate: bool = False


class ToolCallAssertion(StrictModel):
    """Assert that the model invoked a specific tool with expected arguments."""

    type: Literal["tool_call"] = "tool_call"
    name: str = Field(min_length=1)
    arguments: dict[str, Any] | None = None
    exact_arguments: bool = False
    forbid_other_calls: bool = False


class LlmJudgeAssertion(StrictModel):
    """Evaluate response quality against a rubric using a judge model."""

    type: Literal["llm_judge"] = "llm_judge"
    rubric: str = Field(min_length=1)
    min_score: float = Field(default=0.8, ge=0.0, le=1.0)


AssertionSpec = Annotated[
    JsonSchemaAssertion
    | PerformanceAssertion
    | ContainsAssertion
    | NotContainsAssertion
    | RegexAssertion
    | ToolCallAssertion
    | LlmJudgeAssertion,
    Field(discriminator="type"),
]


class TestCase(StrictModel):
    """A single prompt and its associated assertions."""

    id: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    system_prompt: str | None = None
    tools: list[ToolDefinition] = Field(default_factory=list)
    params: GenerationParams | None = None
    assertions: list[AssertionSpec] = Field(min_length=1)


SyncMode = Literal["offline", "online"]


class SyncConfig(StrictModel):
    """Cloud sync configuration for llmcmp runs."""

    mode: SyncMode = "offline"
    org: str = Field(default="personal", min_length=1)
    project: str | None = Field(default=None, min_length=1)
    include_outputs: bool = False


class EvalSuite(StrictModel):
    """Top-level evaluation suite parsed from eval.yaml."""

    suite: str = Field(min_length=1)
    defaults: GenerationParams = Field(default_factory=GenerationParams)
    targets: dict[str, ModelTarget] = Field(default_factory=dict)
    judge: JudgeConfig | None = None
    sync: SyncConfig | None = None
    cases: list[TestCase] = Field(min_length=1)

    @model_validator(mode="after")
    def _reject_duplicate_case_ids(self) -> Self:
        seen: set[str] = set()
        duplicates: list[str] = []
        for case in self.cases:
            if case.id in seen and case.id not in duplicates:
                duplicates.append(case.id)
            seen.add(case.id)
        if duplicates:
            raise ValueError(f"Duplicate test case id(s): {', '.join(duplicates)}")
        return self


class ToolCall(StrictModel):
    """Parsed tool call returned by a model."""

    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str | None = None
    parse_error: str | None = None


class RunTimings(StrictModel):
    """Latency and throughput metrics for a single inference call."""

    ttft_ms: float | None = Field(default=None, ge=0.0)
    total_ms: float = Field(default=0.0, ge=0.0)
    tokens_per_sec: float | None = Field(default=None, ge=0.0)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    load_duration_ms: float | None = Field(default=None, ge=0.0)
    timing_source: Literal["server", "client"] = "client"


class RunResult(StrictModel):
    """Normalized output from a single inference backend request."""

    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    timings: RunTimings = Field(default_factory=RunTimings)
    finish_reason: str | None = None
    error: str | None = None


class AssertionOutcome(StrictModel):
    """Result of evaluating a single assertion against a RunResult."""

    assertion_type: str = Field(min_length=1)
    passed: bool
    message: str = ""
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    details: dict[str, Any] = Field(default_factory=dict)


class CaseRunResult(StrictModel):
    """Single run execution and assertion outcomes for a test case."""

    run_index: int = Field(ge=0)
    result: RunResult
    outcomes: list[AssertionOutcome] = Field(default_factory=list)
    passed: bool


class CaseSummary(StrictModel):
    """Aggregated multi-run summary for a single test case."""

    case_id: str = Field(min_length=1)
    runs: list[CaseRunResult] = Field(min_length=1)
    pass_rate: float = Field(ge=0.0, le=1.0)
    passed: bool
    median_tps: float | None = Field(default=None, ge=0.0)
    median_ttft_ms: float | None = Field(default=None, ge=0.0)
    median_total_ms: float = Field(ge=0.0)


class SuiteRunReport(StrictModel):
    """Complete execution report for a suite against one target."""

    suite: str = Field(min_length=1)
    target: ModelTarget
    runs_per_case: int = Field(default=1, ge=1)
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    cases: list[CaseSummary] = Field(default_factory=list)
    pass_rate: float = Field(ge=0.0, le=1.0)
    median_tps: float | None = Field(default=None, ge=0.0)
    median_ttft_ms: float | None = Field(default=None, ge=0.0)


class DiffStatus(StrEnum):
    """Classification of a test case comparison between baseline and candidate."""

    UNCHANGED_PASS = "unchanged_pass"
    UNCHANGED_FAIL = "unchanged_fail"
    REGRESSION = "regression"
    IMPROVEMENT = "improvement"


class CaseDiff(StrictModel):
    """Per-case behavioral and performance comparison."""

    case_id: str = Field(min_length=1)
    status: DiffStatus
    baseline_passed: bool
    candidate_passed: bool
    baseline_pass_rate: float = Field(ge=0.0, le=1.0)
    candidate_pass_rate: float = Field(ge=0.0, le=1.0)
    baseline_tps: float | None = Field(default=None, ge=0.0)
    candidate_tps: float | None = Field(default=None, ge=0.0)
    tps_delta_pct: float | None = None
    baseline_ttft_ms: float | None = Field(default=None, ge=0.0)
    candidate_ttft_ms: float | None = Field(default=None, ge=0.0)
    ttft_delta_ms: float | None = None
    baseline_failures: list[str] = Field(default_factory=list)
    candidate_failures: list[str] = Field(default_factory=list)


class ComparisonReport(StrictModel):
    """Suite-wide comparison between a baseline target and a candidate target."""

    suite: str = Field(min_length=1)
    baseline_target: ModelTarget
    candidate_target: ModelTarget
    runs_per_case: int = Field(default=1, ge=1)
    case_diffs: list[CaseDiff] = Field(default_factory=list)
    baseline_pass_rate: float = Field(ge=0.0, le=1.0)
    candidate_pass_rate: float = Field(ge=0.0, le=1.0)
    pass_rate_delta: float
    regressions: int = Field(default=0, ge=0)
    improvements: int = Field(default=0, ge=0)
    unchanged_pass: int = Field(default=0, ge=0)
    unchanged_fail: int = Field(default=0, ge=0)
    baseline_median_tps: float | None = Field(default=None, ge=0.0)
    candidate_median_tps: float | None = Field(default=None, ge=0.0)
    tps_delta_pct: float | None = None
    baseline_median_ttft_ms: float | None = Field(default=None, ge=0.0)
    candidate_median_ttft_ms: float | None = Field(default=None, ge=0.0)
    ttft_delta_ms: float | None = None


__all__ = [
    "AssertionOutcome",
    "AssertionSpec",
    "BackendKind",
    "CaseDiff",
    "CaseRunResult",
    "CaseSummary",
    "ComparisonReport",
    "ContainsAssertion",
    "DiffStatus",
    "EvalSuite",
    "GenerationParams",
    "JsonSchemaAssertion",
    "JudgeConfig",
    "LlmJudgeAssertion",
    "ModelTarget",
    "NotContainsAssertion",
    "PerformanceAssertion",
    "RegexAssertion",
    "RunResult",
    "RunTimings",
    "StrictModel",
    "SuiteRunReport",
    "SyncConfig",
    "SyncMode",
    "TestCase",
    "ToolCall",
    "ToolCallAssertion",
    "ToolDefinition",
]
