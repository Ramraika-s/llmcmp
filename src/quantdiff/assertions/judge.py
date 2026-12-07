"""Local LLM-as-a-judge assertion evaluator (`llm_judge`)."""

from __future__ import annotations

import json
import math
import re

from quantdiff.assertions.base import AssertionContext, register_assertion
from quantdiff.backends.base import BackendRequest
from quantdiff.models import AssertionOutcome, GenerationParams, LlmJudgeAssertion, RunResult

_JUDGE_SYSTEM_PROMPT = (
    "You are a strict, objective evaluator grading a candidate AI model's response against "
    "a rubric. Respond ONLY with a valid JSON object matching this exact schema:\n"
    '{"score": <float between 0.0 and 1.0>, "reason": "<concise 1-2 sentence explanation>"}'
)

_FENCE_RE = re.compile(r"^```(?:json)?[ \t]*\r?\n(.*?)\r?\n?```$", re.DOTALL | re.IGNORECASE)


def _build_judge_prompt(
    spec: LlmJudgeAssertion,
    result: RunResult,
    ctx: AssertionContext,
) -> str:
    """Build the grading prompt containing original prompt, candidate response, and rubric."""
    sections: list[str] = []
    if ctx.case is not None:
        sections.append(f"## Original Prompt\n{ctx.case.prompt}")

    response_lines = [result.content] if result.content else []
    if result.tool_calls:
        formatted_calls = [
            f"- {call.name}({json.dumps(call.arguments, sort_keys=True)})"
            for call in result.tool_calls
        ]
        response_lines.append("Tool calls:\n" + "\n".join(formatted_calls))

    candidate_output = "\n".join(response_lines) if response_lines else "<empty>"
    sections.append(f"## Candidate Response\n{candidate_output}")
    sections.append(f"## Evaluation Rubric\n{spec.rubric}")
    return "\n\n".join(sections)


def _parse_judge_verdict(content: str) -> tuple[float, str]:
    """Resiliently parse `{"score": float, "reason": str}` from judge output."""
    trimmed = content.strip()
    candidates: list[str] = [trimmed]

    fence_match = _FENCE_RE.match(trimmed)
    if fence_match:
        candidates.append(fence_match.group(1).strip())

    first_brace = trimmed.find("{")
    last_brace = trimmed.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(trimmed[first_brace : last_brace + 1])

    decoded: object | None = None
    last_err: Exception | None = None
    for candidate in candidates:
        try:
            decoded = json.loads(candidate)
            break
        except json.JSONDecodeError as exc:
            last_err = exc

    if decoded is None:
        raise ValueError(f"Could not parse JSON verdict ({last_err})")
    if not isinstance(decoded, dict):
        raise ValueError(f"Expected JSON object verdict, got {type(decoded).__name__}")

    raw_score = decoded.get("score")
    if isinstance(raw_score, bool) or not isinstance(raw_score, int | float):
        raise ValueError(f"Invalid score value: {raw_score!r}")

    score = float(raw_score)
    if not math.isfinite(score) or score < 0.0 or score > 1.0:
        raise ValueError(f"Score {score} out of valid [0.0, 1.0] range")

    raw_reason = decoded.get("reason")
    reason = raw_reason.strip() if isinstance(raw_reason, str) and raw_reason.strip() else ""
    if not reason:
        reason = "No reason provided"

    return score, reason


@register_assertion("llm_judge")
async def evaluate_llm_judge(
    spec: LlmJudgeAssertion,
    result: RunResult,
    ctx: AssertionContext,
) -> AssertionOutcome:
    """Evaluate response quality against a rubric using a configured judge model."""
    if ctx.judge_target is None or ctx.judge_backend is None:
        return AssertionOutcome(
            assertion_type=spec.type,
            passed=False,
            message="No judge target configured for llm_judge assertion",
        )

    judge_request = BackendRequest(
        prompt=_build_judge_prompt(spec, result, ctx),
        system_prompt=_JUDGE_SYSTEM_PROMPT,
        params=GenerationParams(temperature=ctx.judge_temperature),
    )
    judge_result = await ctx.judge_backend.generate(ctx.judge_target, judge_request)

    if judge_result.error:
        return AssertionOutcome(
            assertion_type=spec.type,
            passed=False,
            score=None,
            message=f"Judge inference error: {judge_result.error}",
            details={
                "judge_target": ctx.judge_target.display_name,
                "error": judge_result.error,
            },
        )

    try:
        score, reason = _parse_judge_verdict(judge_result.content)
    except ValueError as exc:
        return AssertionOutcome(
            assertion_type=spec.type,
            passed=False,
            score=None,
            message=f"Judge returned invalid verdict: {exc}",
            details={"raw_output": judge_result.content[:300]},
        )

    passed = score >= spec.min_score
    return AssertionOutcome(
        assertion_type=spec.type,
        passed=passed,
        score=score,
        message=f"score={score:.2f} (min={spec.min_score:.2f}): {reason}",
        details={
            "judge_target": ctx.judge_target.display_name,
            "score": score,
            "min_score": spec.min_score,
            "reason": reason,
        },
    )


__all__ = ["evaluate_llm_judge"]
