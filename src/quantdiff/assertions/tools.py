"""Tool-calling assertion evaluator (`tool_call`)."""

from __future__ import annotations

from typing import Any

from quantdiff.assertions.base import AssertionContext, register_assertion
from quantdiff.models import AssertionOutcome, RunResult, ToolCallAssertion


def _matches_subset(expected: Any, actual: Any) -> bool:
    """Recursively check that `expected` is a structural subset of `actual`."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        return all(k in actual and _matches_subset(v, actual[k]) for k, v in expected.items())

    if isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            return False
        return all(_matches_subset(e, a) for e, a in zip(expected, actual, strict=True))

    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual

    return expected == actual


def _matches_exact(expected: Any, actual: Any) -> bool:
    """Recursively check exact equality while distinguishing bool from int."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or expected.keys() != actual.keys():
            return False
        return all(_matches_exact(v, actual[k]) for k, v in expected.items())

    if isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            return False
        return all(_matches_exact(e, a) for e, a in zip(expected, actual, strict=True))

    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual

    return expected == actual


@register_assertion("tool_call")
def evaluate_tool_call(
    spec: ToolCallAssertion,
    result: RunResult,
    ctx: AssertionContext,
) -> AssertionOutcome:
    """Assert that the model invoked `spec.name` with valid, expected arguments."""
    del ctx
    if not result.tool_calls:
        return AssertionOutcome(
            assertion_type=spec.type,
            passed=False,
            message=f"Expected tool call '{spec.name}', but model returned no tool calls",
            details={"expected": spec.name, "called": []},
        )

    matching = [call for call in result.tool_calls if call.name == spec.name]
    other_names = [call.name for call in result.tool_calls if call.name != spec.name]

    if not matching:
        called = [call.name for call in result.tool_calls]
        return AssertionOutcome(
            assertion_type=spec.type,
            passed=False,
            message=f"Expected tool call '{spec.name}', but model called: {', '.join(called)}",
            details={"expected": spec.name, "called": called},
        )

    if spec.forbid_other_calls and other_names:
        return AssertionOutcome(
            assertion_type=spec.type,
            passed=False,
            message=(
                f"Forbidden extra tool call(s) alongside '{spec.name}': {', '.join(other_names)}"
            ),
            details={"expected": spec.name, "forbidden_calls": other_names},
        )

    valid_matching = [call for call in matching if call.parse_error is None]
    if not valid_matching:
        first_bad = matching[0]
        return AssertionOutcome(
            assertion_type=spec.type,
            passed=False,
            message=f"Tool call '{spec.name}' had unparseable arguments: {first_bad.parse_error}",
            details={
                "expected": spec.name,
                "parse_error": first_bad.parse_error,
                "raw_arguments": first_bad.raw_arguments,
            },
        )

    if spec.arguments is None:
        return AssertionOutcome(
            assertion_type=spec.type,
            passed=True,
            message=f"Called tool '{spec.name}'",
            details={"tool": spec.name},
        )

    matcher = _matches_exact if spec.exact_arguments else _matches_subset
    for call in valid_matching:
        if matcher(spec.arguments, call.arguments):
            return AssertionOutcome(
                assertion_type=spec.type,
                passed=True,
                message=f"Called tool '{spec.name}' with expected arguments",
                details={"tool": spec.name, "arguments": call.arguments},
            )

    observed = [call.arguments for call in valid_matching]
    return AssertionOutcome(
        assertion_type=spec.type,
        passed=False,
        message=(
            f"Tool call '{spec.name}' arguments mismatch: "
            f"expected {spec.arguments}, got {observed[0]}"
        ),
        details={"tool": spec.name, "expected": spec.arguments, "observed": observed},
    )


__all__ = ["evaluate_tool_call"]
