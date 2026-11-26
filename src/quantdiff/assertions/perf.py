"""Performance threshold assertion (TPS, TTFT, total latency)."""

from __future__ import annotations

from quantdiff.assertions.base import AssertionContext, register_assertion
from quantdiff.models import AssertionOutcome, PerformanceAssertion, RunResult


@register_assertion("performance")
def evaluate_performance(
    spec: PerformanceAssertion,
    result: RunResult,
    ctx: AssertionContext,
) -> AssertionOutcome:
    """Evaluate all configured throughput and latency thresholds."""
    del ctx
    timings = result.timings
    violations: list[str] = []

    if spec.min_tps is not None:
        if timings.tokens_per_sec is None:
            violations.append(f"tokens_per_sec unavailable (min_tps={spec.min_tps:.2f})")
        elif timings.tokens_per_sec < spec.min_tps:
            violations.append(
                f"tokens_per_sec {timings.tokens_per_sec:.2f} < min_tps {spec.min_tps:.2f}"
            )

    if spec.max_ttft_ms is not None:
        if timings.ttft_ms is None:
            violations.append(f"ttft_ms unavailable (max_ttft_ms={spec.max_ttft_ms:.2f})")
        elif timings.ttft_ms > spec.max_ttft_ms:
            violations.append(f"ttft_ms {timings.ttft_ms:.2f} > max_ttft_ms {spec.max_ttft_ms:.2f}")

    if spec.max_total_ms is not None and timings.total_ms > spec.max_total_ms:
        violations.append(f"total_ms {timings.total_ms:.2f} > max_total_ms {spec.max_total_ms:.2f}")

    passed = len(violations) == 0
    message = (
        "All performance thresholds met"
        if passed
        else f"Performance threshold(s) failed: {'; '.join(violations)}"
    )
    return AssertionOutcome(
        assertion_type=spec.type,
        passed=passed,
        message=message,
        details={
            "tokens_per_sec": timings.tokens_per_sec,
            "ttft_ms": timings.ttft_ms,
            "total_ms": timings.total_ms,
            "timing_source": timings.timing_source,
            "violations": violations,
        },
    )


__all__ = ["evaluate_performance"]
