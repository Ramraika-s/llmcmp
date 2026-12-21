"""Pydantic v2 schemas for the json-extraction example suite."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class LineItem(BaseModel):
    """Single billed line item on an invoice."""

    description: str
    quantity: int = Field(ge=1)
    unit_price: float = Field(ge=0.0)


class Invoice(BaseModel):
    """Structured invoice extraction contract."""

    vendor: str
    invoice_number: str
    total: float
    currency: Literal["USD", "EUR", "GBP"]
    line_items: list[LineItem]


class SupportTicket(BaseModel):
    """Customer support triage extraction contract."""

    category: Literal["billing", "bug", "feature", "account"]
    priority: Literal["low", "medium", "high", "urgent"]
    summary: str
    requires_escalation: bool
