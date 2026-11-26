"""JSON and Pydantic schema validation assertion."""

from __future__ import annotations

import json
import re

from pydantic import ValidationError

from quantdiff.assertions.base import AssertionContext, register_assertion
from quantdiff.loader import SchemaResolutionError, resolve_schema
from quantdiff.models import AssertionOutcome, JsonSchemaAssertion, RunResult

_OPEN_FENCE_RE = re.compile(r"^```(?:json)?[ \t]*\r?\n", re.IGNORECASE)


def _extract_json_payload(content: str, strip_markdown_fences: bool) -> str:
    """Trim whitespace and optionally unwrap a single outer markdown code fence."""
    trimmed = content.strip()
    if not strip_markdown_fences:
        return trimmed

    match = _OPEN_FENCE_RE.match(trimmed)
    if match and trimmed.endswith("```"):
        inner = trimmed[match.end() : -3]
        return inner.strip()

    return trimmed


@register_assertion("json_schema")
def evaluate_json_schema(
    spec: JsonSchemaAssertion,
    result: RunResult,
    ctx: AssertionContext,
) -> AssertionOutcome:
    """Validate response content as JSON and optionally against a Pydantic model."""
    payload = _extract_json_payload(result.content, spec.strip_markdown_fences)

    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError as exc:
        return AssertionOutcome(
            assertion_type=spec.type,
            passed=False,
            message=f"Invalid JSON: {exc.msg} (line {exc.lineno}, col {exc.colno})",
            details={"error": str(exc)},
        )

    if spec.schema_ref is None:
        return AssertionOutcome(
            assertion_type=spec.type,
            passed=True,
            message="Valid JSON",
        )

    schema_cls = ctx.schemas.get(spec.schema_ref)
    if schema_cls is None:
        try:
            schema_cls = resolve_schema(spec.schema_ref)
        except SchemaResolutionError as exc:
            return AssertionOutcome(
                assertion_type=spec.type,
                passed=False,
                message=str(exc),
                details={"schema": spec.schema_ref, "error": str(exc)},
            )

    try:
        schema_cls.model_validate(parsed)
    except ValidationError as exc:
        structured_errors: list[dict[str, object]] = []
        formatted_parts: list[str] = []
        for err in exc.errors():
            loc = ".".join(str(part) for part in err.get("loc", ())) or "<root>"
            msg = err.get("msg", "Invalid value")
            formatted_parts.append(f"{loc}: {msg}")
            structured_errors.append({"loc": loc, "msg": msg, "type": err.get("type", "")})
        return AssertionOutcome(
            assertion_type=spec.type,
            passed=False,
            message=f"Schema validation failed: {'; '.join(formatted_parts)}",
            details={"schema": spec.schema_ref, "errors": structured_errors},
        )

    return AssertionOutcome(
        assertion_type=spec.type,
        passed=True,
        message=f"Matched schema '{spec.schema_ref}'",
        details={"schema": spec.schema_ref},
    )


__all__ = ["evaluate_json_schema"]
