"""Text-matching assertions: contains, not_contains, and regex."""

from __future__ import annotations

import re

from quantdiff.assertions.base import AssertionContext, register_assertion
from quantdiff.models import (
    AssertionOutcome,
    ContainsAssertion,
    NotContainsAssertion,
    RegexAssertion,
    RunResult,
)

_REGEX_FLAG_MAP: dict[str, int] = {
    "ignorecase": re.IGNORECASE,
    "multiline": re.MULTILINE,
    "dotall": re.DOTALL,
}


@register_assertion("contains")
def evaluate_contains(
    spec: ContainsAssertion,
    result: RunResult,
    ctx: AssertionContext,
) -> AssertionOutcome:
    """Assert that response text contains expected substring(s)."""
    del ctx
    haystack = result.content if spec.case_sensitive else result.content.lower()
    matched: list[str] = []
    missing: list[str] = []

    for value in spec.values:
        needle = value if spec.case_sensitive else value.lower()
        if needle in haystack:
            matched.append(value)
        else:
            missing.append(value)

    if spec.match_all:
        passed = len(missing) == 0
        message = (
            f"Matched all {len(spec.values)} expected substring(s)"
            if passed
            else f"Missing expected substring(s): {', '.join(missing)}"
        )
        return AssertionOutcome(
            assertion_type=spec.type,
            passed=passed,
            message=message,
            details={"matched": matched, "missing": missing},
        )

    passed = len(matched) > 0
    message = (
        f"Matched expected substring(s): {', '.join(matched)}"
        if passed
        else f"None of expected substring(s) found: {', '.join(spec.values)}"
    )
    return AssertionOutcome(
        assertion_type=spec.type,
        passed=passed,
        message=message,
        details={"matched": matched, "expected_any": list(spec.values)},
    )


@register_assertion("not_contains")
def evaluate_not_contains(
    spec: NotContainsAssertion,
    result: RunResult,
    ctx: AssertionContext,
) -> AssertionOutcome:
    """Assert that response text does not contain forbidden substring(s)."""
    del ctx
    haystack = result.content if spec.case_sensitive else result.content.lower()
    found: list[str] = []

    for value in spec.values:
        needle = value if spec.case_sensitive else value.lower()
        if needle in haystack:
            found.append(value)

    passed = len(found) == 0
    message = (
        "No forbidden substrings found"
        if passed
        else f"Found forbidden substring(s): {', '.join(found)}"
    )
    return AssertionOutcome(
        assertion_type=spec.type,
        passed=passed,
        message=message,
        details={"found": found},
    )


@register_assertion("regex")
def evaluate_regex(
    spec: RegexAssertion,
    result: RunResult,
    ctx: AssertionContext,
) -> AssertionOutcome:
    """Assert that response text matches (or does not match) a regular expression."""
    del ctx
    flags = 0
    for flag_name in spec.flags:
        flags |= _REGEX_FLAG_MAP[flag_name]

    try:
        pattern = re.compile(spec.pattern, flags)
    except re.error as exc:
        return AssertionOutcome(
            assertion_type=spec.type,
            passed=False,
            message=f"Invalid regex pattern: {exc}",
            details={"pattern": spec.pattern, "error": str(exc)},
        )

    match = pattern.search(result.content)
    matched = match is not None
    passed = (not matched) if spec.negate else matched

    if spec.negate:
        message = (
            f"Pattern /{spec.pattern}/ did not match (as expected)"
            if passed
            else f"Pattern /{spec.pattern}/ matched unexpectedly"
        )
    else:
        message = (
            f"Pattern /{spec.pattern}/ matched"
            if passed
            else f"Pattern /{spec.pattern}/ did not match"
        )

    return AssertionOutcome(
        assertion_type=spec.type,
        passed=passed,
        message=message,
        details={"pattern": spec.pattern, "matched": matched, "negate": spec.negate},
    )


__all__ = ["evaluate_contains", "evaluate_not_contains", "evaluate_regex"]
