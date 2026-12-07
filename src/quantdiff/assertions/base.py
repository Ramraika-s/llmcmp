"""Assertion registry, evaluation context, and async/sync dispatch."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from quantdiff.models import AssertionOutcome, AssertionSpec, ModelTarget, RunResult, TestCase

if TYPE_CHECKING:
    from quantdiff.backends.base import InferenceBackend


class UnknownAssertionError(LookupError):
    """Raised when no evaluator is registered for an assertion type."""


@dataclass(frozen=True)
class AssertionContext:
    """Runtime context passed to assertion evaluators."""

    case: TestCase | None = None
    schemas: Mapping[str, type[BaseModel]] = field(default_factory=dict)
    judge_target: ModelTarget | None = None
    judge_backend: InferenceBackend | None = None
    judge_temperature: float = 0.0


AssertionHandler = Callable[
    [Any, RunResult, AssertionContext],
    AssertionOutcome | Awaitable[AssertionOutcome],
]

_REGISTRY: dict[str, AssertionHandler] = {}


def register_assertion(assertion_type: str) -> Callable[[AssertionHandler], AssertionHandler]:
    """Decorator to register an assertion evaluator for `assertion_type`."""

    def _decorator(func: AssertionHandler) -> AssertionHandler:
        if assertion_type in _REGISTRY:
            raise ValueError(f"Assertion type '{assertion_type}' is already registered.")
        _REGISTRY[assertion_type] = func
        return func

    return _decorator


def get_registered_assertions() -> tuple[str, ...]:
    """Return sorted names of all registered assertion types."""
    return tuple(sorted(_REGISTRY))


async def evaluate_assertion(
    spec: AssertionSpec,
    result: RunResult,
    ctx: AssertionContext | None = None,
) -> AssertionOutcome:
    """Evaluate a single AssertionSpec against a RunResult."""
    if result.error:
        return AssertionOutcome(
            assertion_type=spec.type,
            passed=False,
            message=f"Inference error: {result.error}",
            details={"inference_error": result.error},
        )

    handler = _REGISTRY.get(spec.type)
    if handler is None:
        raise UnknownAssertionError(f"No evaluator registered for assertion type '{spec.type}'")

    context = ctx if ctx is not None else AssertionContext()
    outcome = handler(spec, result, context)
    if inspect.isawaitable(outcome):
        return await outcome
    return outcome


async def evaluate_case_assertions(
    specs: Sequence[AssertionSpec],
    result: RunResult,
    ctx: AssertionContext | None = None,
) -> list[AssertionOutcome]:
    """Evaluate all assertions for a case run in declaration order."""
    context = ctx if ctx is not None else AssertionContext()
    return [await evaluate_assertion(spec, result, context) for spec in specs]


__all__ = [
    "AssertionContext",
    "AssertionHandler",
    "UnknownAssertionError",
    "evaluate_assertion",
    "evaluate_case_assertions",
    "get_registered_assertions",
    "register_assertion",
]
