"""Pydantic schema for the ci-gate example suite."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class StatusSummary(BaseModel):
    """Structured release readiness summary."""

    service: str
    status: Literal["healthy", "degraded", "down"]
    ready: bool
