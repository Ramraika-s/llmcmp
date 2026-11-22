"""llama.cpp (`llama-server`) SSE streaming backend with native timings."""

from __future__ import annotations

from typing import Any

from quantdiff.backends.openai_compat import OpenAICompatBackend
from quantdiff.models import RunTimings


class LlamaCppBackend(OpenAICompatBackend):
    """SSE adapter for `llama-server` that extracts native server-side `timings`."""

    def _extract_server_timings(
        self,
        last_chunk: dict[str, Any] | None,
        raw_timings: dict[str, Any] | None,
        client_timings: RunTimings,
    ) -> RunTimings:
        timings = raw_timings
        if timings is None and isinstance(last_chunk, dict):
            candidate = last_chunk.get("timings")
            if isinstance(candidate, dict):
                timings = candidate

        if not isinstance(timings, dict):
            return client_timings

        predicted_n = timings.get("predicted_n")
        predicted_ms = timings.get("predicted_ms")
        predicted_tps = timings.get("predicted_per_second")

        tokens_per_sec: float | None = None
        if isinstance(predicted_tps, int | float) and predicted_tps > 0:
            tokens_per_sec = float(predicted_tps)
        elif (
            isinstance(predicted_n, int)
            and predicted_n > 0
            and isinstance(predicted_ms, int | float)
            and predicted_ms > 0
        ):
            tokens_per_sec = predicted_n / (float(predicted_ms) / 1000.0)

        prompt_tokens = client_timings.prompt_tokens
        if prompt_tokens is None and isinstance(timings.get("prompt_n"), int):
            prompt_tokens = timings["prompt_n"]

        completion_tokens = client_timings.completion_tokens
        if isinstance(predicted_n, int) and predicted_n >= 0:
            completion_tokens = predicted_n

        ttft_ms = client_timings.ttft_ms
        if ttft_ms is None and isinstance(timings.get("prompt_ms"), int | float):
            ttft_ms = max(0.0, float(timings["prompt_ms"]))

        return RunTimings(
            ttft_ms=ttft_ms,
            total_ms=client_timings.total_ms,
            tokens_per_sec=tokens_per_sec
            if tokens_per_sec is not None
            else client_timings.tokens_per_sec,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            load_duration_ms=client_timings.load_duration_ms,
            timing_source="server" if tokens_per_sec is not None else "client",
        )


__all__ = ["LlamaCppBackend"]
