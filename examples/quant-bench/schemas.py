"""Strict Pydantic v2 schemas for the quant-bench quantization benchmark."""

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
    currency: Literal["USD", "EUR", "INR", "GBP"]
    line_items: list[LineItem]


class SupportTicket(BaseModel):
    """Customer support triage classification contract."""

    category: Literal["billing", "bug", "feature", "account"]
    priority: Literal["low", "medium", "high", "urgent"]
    summary: str
    requires_escalation: bool


class CalendarEvent(BaseModel):
    """Structured calendar event extraction contract."""

    title: str
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    duration_minutes: int = Field(ge=1)
    attendees: list[str]


class SqlQueryResult(BaseModel):
    """Structured SQL generation and safety metadata contract."""

    sql: str
    tables: list[str]
    read_only: bool


class ContactRecord(BaseModel):
    """Contact card extraction contract."""

    full_name: str
    email: str
    phone: str | None = None
    tags: list[str]
