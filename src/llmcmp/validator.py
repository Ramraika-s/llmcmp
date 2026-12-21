"""Static offline validator for llmcmp evaluation suites."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field

from llmcmp.auth import AuthError, load_credentials
from llmcmp.loader import (
    ConfigLoadError,
    SchemaResolutionError,
    TargetResolutionError,
    load_suite,
    resolve_judge_target,
    resolve_schema,
)
from llmcmp.models import (
    JsonSchemaAssertion,
    LlmJudgeAssertion,
    RegexAssertion,
    StrictModel,
    SyncMode,
)

_REGEX_FLAG_MAP: dict[str, int] = {
    "ignorecase": re.IGNORECASE,
    "multiline": re.MULTILINE,
    "dotall": re.DOTALL,
}


class ValidationIssue(StrictModel):
    """A single error or warning discovered during static suite validation."""

    severity: Literal["error", "warning"]
    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    case_id: str | None = None


class ValidationReport(StrictModel):
    """Structured result of statically validating an eval.yaml suite."""

    suite_path: str
    valid: bool
    suite_name: str | None = None
    case_count: int = Field(default=0, ge=0)
    assertion_counts: dict[str, int] = Field(default_factory=dict)
    resolved_schemas: list[str] = Field(default_factory=list)
    sync_mode: SyncMode | None = None
    issues: list[ValidationIssue] = Field(default_factory=list)

    @property
    def errors(self) -> list[ValidationIssue]:
        """Return all error-severity validation issues."""
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        """Return all warning-severity validation issues."""
        return [issue for issue in self.issues if issue.severity == "warning"]


def _find_duplicate_case_ids(raw_cases: object) -> list[str]:
    """Return duplicate case IDs in order of first duplicate appearance."""
    if not isinstance(raw_cases, list):
        return []
    seen: set[str] = set()
    duplicates: list[str] = []
    for entry in raw_cases:
        if not isinstance(entry, dict):
            continue
        case_id = entry.get("id")
        if not isinstance(case_id, str) or not case_id:
            continue
        if case_id in seen and case_id not in duplicates:
            duplicates.append(case_id)
        seen.add(case_id)
    return duplicates


def validate_suite_file(suite_path: str | Path) -> ValidationReport:
    """Validate an eval.yaml suite file offline without contacting any inference server."""
    path = Path(suite_path)
    issues: list[ValidationIssue] = []

    if not path.is_file():
        issues.append(
            ValidationIssue(
                severity="error",
                code="file_not_found",
                message=f"Suite file '{path}' does not exist.",
            )
        )
        return ValidationReport(suite_path=str(path), valid=False, issues=issues)

    try:
        content = path.read_text(encoding="utf-8")
    except OSError as exc:
        issues.append(
            ValidationIssue(
                severity="error",
                code="file_read_error",
                message=f"Failed to read suite file '{path}': {exc}",
            )
        )
        return ValidationReport(suite_path=str(path), valid=False, issues=issues)

    try:
        raw = yaml.safe_load(content)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        location = f" at line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""
        issues.append(
            ValidationIssue(
                severity="error",
                code="yaml_syntax",
                message=f"Invalid YAML syntax in '{path}'{location}: {exc}",
            )
        )
        return ValidationReport(suite_path=str(path), valid=False, issues=issues)

    if raw is None:
        issues.append(
            ValidationIssue(
                severity="error",
                code="yaml_syntax",
                message=f"Suite file '{path}' is empty.",
            )
        )
        return ValidationReport(suite_path=str(path), valid=False, issues=issues)

    if not isinstance(raw, dict):
        issues.append(
            ValidationIssue(
                severity="error",
                code="yaml_syntax",
                message=(
                    f"Suite file '{path}' must have a YAML mapping at the root, "
                    f"got {type(raw).__name__}."
                ),
            )
        )
        return ValidationReport(suite_path=str(path), valid=False, issues=issues)

    dup_ids = _find_duplicate_case_ids(raw.get("cases"))
    for dup_id in dup_ids:
        issues.append(
            ValidationIssue(
                severity="error",
                code="duplicate_case_id",
                case_id=dup_id,
                message=f"Duplicate test case id: '{dup_id}'.",
            )
        )

    try:
        suite = load_suite(path)
    except ConfigLoadError as exc:
        if not dup_ids or "Duplicate test case id" not in str(exc):
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="schema_invalid",
                    message=str(exc),
                )
            )
        return ValidationReport(suite_path=str(path), valid=False, issues=issues)

    base_dir = path.resolve().parent
    assertion_counts: dict[str, int] = {}
    resolved_schemas: list[str] = []
    checked_schema_errors: dict[str, str] = {}
    has_llm_judge = False

    for case in suite.cases:
        for assertion in case.assertions:
            assertion_counts[assertion.type] = assertion_counts.get(assertion.type, 0) + 1

            if isinstance(assertion, JsonSchemaAssertion) and assertion.schema_ref is not None:
                ref = assertion.schema_ref
                if ref in checked_schema_errors:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            code="schema_resolution",
                            case_id=case.id,
                            message=checked_schema_errors[ref],
                        )
                    )
                elif ref not in resolved_schemas:
                    try:
                        resolve_schema(ref, base_dir=base_dir)
                    except SchemaResolutionError as exc:
                        err_msg = str(exc)
                        checked_schema_errors[ref] = err_msg
                        issues.append(
                            ValidationIssue(
                                severity="error",
                                code="schema_resolution",
                                case_id=case.id,
                                message=err_msg,
                            )
                        )
                    else:
                        resolved_schemas.append(ref)

            elif isinstance(assertion, RegexAssertion):
                flags = 0
                for flag_name in assertion.flags:
                    flags |= _REGEX_FLAG_MAP[flag_name]
                try:
                    re.compile(assertion.pattern, flags)
                except re.error as exc:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            code="invalid_regex",
                            case_id=case.id,
                            message=f"Invalid regex pattern /{assertion.pattern}/: {exc}",
                        )
                    )

            elif isinstance(assertion, LlmJudgeAssertion):
                has_llm_judge = True

    if suite.judge is not None:
        try:
            resolve_judge_target(suite)
        except TargetResolutionError as exc:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_judge_target",
                    message=str(exc),
                )
            )

    effective_sync_mode: SyncMode = suite.sync.mode if suite.sync is not None else "offline"
    if effective_sync_mode == "online":
        creds_available = False
        try:
            creds_available = load_credentials() is not None
        except AuthError as exc:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    code="missing_credentials",
                    message=(
                        f"sync.mode is 'online', but stored credentials could not be read: {exc}"
                    ),
                )
            )
        else:
            if not creds_available:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="missing_credentials",
                        message=(
                            "sync.mode is 'online', but no local credentials or LLMCMP_API_KEY "
                            "were found. Run `lcmp auth login` or pass `--offline`."
                        ),
                    )
                )

    if has_llm_judge and suite.judge is None:
        issues.append(
            ValidationIssue(
                severity="warning",
                code="missing_judge_target",
                message=(
                    "Suite contains `llm_judge` assertions without a `judge:` target in "
                    "eval.yaml; pass `--judge <backend:model>` when running."
                ),
            )
        )

    valid = not any(issue.severity == "error" for issue in issues)
    return ValidationReport(
        suite_path=str(path),
        valid=valid,
        suite_name=suite.suite,
        case_count=len(suite.cases),
        assertion_counts=assertion_counts,
        resolved_schemas=resolved_schemas,
        sync_mode=effective_sync_mode,
        issues=issues,
    )


__all__ = [
    "ValidationIssue",
    "ValidationReport",
    "validate_suite_file",
]
