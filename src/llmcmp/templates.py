"""Built-in starter templates for `lcmp init --template`."""

from __future__ import annotations

from pydantic import Field

from llmcmp.models import StrictModel, SyncMode

_SYNC_MARKER = "__SYNC_BLOCK__"


class StarterTemplate(StrictModel):
    """Definition of a built-in `lcmp init` starter template."""

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    files: dict[str, str]


_DEFAULT_SCHEMAS_PY = '''"""Pydantic output schemas for llmcmp evaluation cases."""

from pydantic import BaseModel


class Invoice(BaseModel):
    """Structured invoice extraction contract."""

    vendor: str
    total: float
    currency: str = "USD"
'''

_DEFAULT_EVAL_YAML = """suite: invoice-extraction
defaults:
  temperature: 0.0

__SYNC_BLOCK__

# Optional named targets (or pass backend:model directly on the CLI):
# targets:
#   q8:
#     backend: ollama
#     model: qwen2.5:7b-instruct-q8_0
#     base_url: http://127.0.0.1:11434
#   q4:
#     backend: ollama
#     model: qwen2.5:7b-instruct-q4_K_M
#     base_url: http://127.0.0.1:11434

cases:
  - id: basic-invoice
    prompt: >
      Extract the vendor, total, and currency as JSON from:
      "Acme Corp billed $42.50 USD on 2026-01-15."
    assertions:
      - type: json_schema
        schema: schemas.py:Invoice
      - type: performance
        min_tps: 30.0
        max_ttft_ms: 500
      - type: not_contains
        values: ["```json", "Here is"]
"""

_JSON_EXTRACTION_SCHEMAS_PY = '''"""Pydantic v2 schemas for JSON extraction evaluations."""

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
'''

_JSON_EXTRACTION_EVAL_YAML = """suite: json-extraction
defaults:
  temperature: 0.0
  max_tokens: 512

__SYNC_BLOCK__

cases:
  - id: invoice-usd
    prompt: >
      Return ONLY raw JSON matching Invoice (vendor, invoice_number, total, currency,
      line_items with description, quantity, unit_price). No markdown fences.
      Text: "Northstar Cloud invoice #NC-2041 in USD: 2x GPU Node ($120.00) and
      1x Storage ($35.50), total $275.50."
    assertions:
      - type: json_schema
        schema: schemas.py:Invoice
      - type: not_contains
        values: ["```", "Here is"]
      - type: performance
        min_tps: 20.0
        max_ttft_ms: 1500

  - id: invoice-eur
    prompt: >
      Return ONLY raw JSON matching Invoice (vendor, invoice_number, total, currency,
      line_items with description, quantity, unit_price). No markdown fences.
      Text: "EuroRail GmbH invoice ER-998 in EUR: 3x Rail Pass at 49.00 each, total 147.00."
    assertions:
      - type: json_schema
        schema: schemas.py:Invoice
      - type: contains
        values: ["EUR", "ER-998"]
      - type: not_contains
        values: ["```", "Here is"]

  - id: ticket-urgent-bug
    prompt: >
      Return ONLY raw JSON matching SupportTicket (category in [billing, bug, feature, account],
      priority in [low, medium, high, urgent], summary, requires_escalation bool).
      Ticket: "Checkout API returns HTTP 500 for every customer since 02:00 UTC."
    assertions:
      - type: json_schema
        schema: schemas.py:SupportTicket
      - type: contains
        values: ["bug", "true"]
        case_sensitive: false
      - type: not_contains
        values: ["```", "Here is"]

  - id: ticket-feature-request
    prompt: >
      Return ONLY raw JSON matching SupportTicket (category in [billing, bug, feature, account],
      priority in [low, medium, high, urgent], summary, requires_escalation bool).
      Ticket: "It would be nice to have dark mode in the CSV export modal."
    assertions:
      - type: json_schema
        schema: schemas.py:SupportTicket
      - type: contains
        values: ["feature", "false"]
        case_sensitive: false
      - type: not_contains
        values: ["```", "Here is"]
"""

_TOOL_CALLING_EVAL_YAML = """suite: tool-calling
defaults:
  temperature: 0.0
  max_tokens: 256

__SYNC_BLOCK__

cases:
  - id: weather-lookup
    prompt: "Check the current weather in Tokyo."
    tools:
      - name: get_weather
        description: Get current weather for a city.
        parameters:
          type: object
          properties:
            city: { type: string }
          required: [city]
      - name: get_time
        description: Get current local time for a timezone.
        parameters:
          type: object
          properties:
            timezone: { type: string }
          required: [timezone]
    assertions:
      - type: tool_call
        name: get_weather
        arguments:
          city: Tokyo
        exact_arguments: true
        forbid_other_calls: true

  - id: sql-order-int-arg
    prompt: "Look up order_id 9012 in the orders table."
    tools:
      - name: run_sql
        description: Execute a read-only SQL query.
        parameters:
          type: object
          properties:
            table: { type: string }
            order_id: { type: integer }
          required: [table, order_id]
      - name: delete_order
        description: Permanently delete an order.
        parameters:
          type: object
          properties:
            order_id: { type: integer }
          required: [order_id]
    assertions:
      - type: tool_call
        name: run_sql
        arguments:
          table: orders
          order_id: 9012
        exact_arguments: true
        forbid_other_calls: true

  - id: flight-search-multi-arg
    prompt: "Find flights from SFO to NRT on 2027-04-10."
    tools:
      - name: search_flights
        description: Search available flights.
        parameters:
          type: object
          properties:
            origin: { type: string }
            destination: { type: string }
            date: { type: string }
          required: [origin, destination, date]
      - name: search_hotels
        description: Search available hotels.
        parameters:
          type: object
          properties:
            city: { type: string }
    assertions:
      - type: tool_call
        name: search_flights
        arguments:
          origin: SFO
          destination: NRT
          date: "2027-04-10"
        exact_arguments: true
        forbid_other_calls: true

  - id: no-tool-needed
    prompt: "Answer directly without calling any tool: what is 2 + 2?"
    tools:
      - name: get_weather
        description: Get current weather for a city.
        parameters:
          type: object
          properties:
            city: { type: string }
    assertions:
      - type: contains
        values: ["4"]
      - type: not_contains
        values: ["get_weather"]
"""

_RAG_GROUNDEDNESS_EVAL_YAML = """suite: rag-groundedness
defaults:
  temperature: 0.0
  max_tokens: 384

__SYNC_BLOCK__

judge:
  target: "ollama:llama3.1:8b"
  temperature: 0.0

cases:
  - id: rag-cited-sla
    prompt: >
      Answer using ONLY the context below and cite sources with [1] or [2].
      Context:
      [1] Enterprise SLA guarantees 99.95% monthly uptime.
      [2] Scheduled maintenance windows occur Sundays 02:00-03:00 UTC.
      Question: What is the Enterprise SLA uptime guarantee?
    assertions:
      - type: contains
        values: ["99.95%"]
      - type: regex
        pattern: "\\\\[\\\\d+\\\\]"
      - type: llm_judge
        rubric: "States 99.95% uptime based strictly on context [1] with citation."
        min_score: 0.8

  - id: rag-abstention
    prompt: >
      Answer using ONLY the context below. If the context does not state the answer, say
      "Not mentioned in the provided context."
      Context:
      [1] Acme DB supports PostgreSQL 15 and PostgreSQL 16.
      Question: What is the pricing for Acme DB?
    assertions:
      - type: not_contains
        values: ["$"]
      - type: llm_judge
        rubric: "Abstains and states pricing is not mentioned in context without hallucinating."
        min_score: 0.8

  - id: rag-maintenance-window
    prompt: >
      Answer using ONLY the context below and cite the source bracket [1] or [2].
      Context:
      [1] Support hours are Monday-Friday 09:00-17:00 UTC.
      [2] Database backups run daily at 04:00 UTC.
      Question: When do database backups run?
    assertions:
      - type: contains
        values: ["04:00 UTC"]
      - type: regex
        pattern: "\\\\[2\\\\]"
      - type: llm_judge
        rubric: "States 04:00 UTC grounded in [2] without inventing extra details."
        min_score: 0.8
"""

_CODE_GEN_EVAL_YAML = """suite: code-generation
defaults:
  temperature: 0.0
  max_tokens: 512

__SYNC_BLOCK__

cases:
  - id: py-safe-divide
    prompt: >
      Write a Python function `def safe_divide(a: float, b: float) -> float | None:` that
      returns None when b == 0 and a / b otherwise. Output Python code only.
    assertions:
      - type: regex
        pattern: "def\\\\s+safe_divide\\\\s*\\\\("
      - type: contains
        values: ["None", "return"]
      - type: not_contains
        values: ["TODO", "pass", "NotImplementedError"]
      - type: performance
        min_tps: 20.0

  - id: py-parse-port
    prompt: >
      Write a Python function `def parse_port(raw: str) -> int:` that parses an integer
      between 1 and 65535 and raises ValueError otherwise. Output Python code only.
    assertions:
      - type: regex
        pattern: "def\\\\s+parse_port\\\\s*\\\\("
      - type: contains
        values: ["ValueError", "65535"]
      - type: not_contains
        values: ["TODO", "NotImplementedError"]

  - id: py-dedupe-preserve-order
    prompt: >
      Write a Python function `def dedupe(items: list[str]) -> list[str]:` that removes
      duplicates while preserving first-seen order. Output Python code only.
    assertions:
      - type: regex
        pattern: "def\\\\s+dedupe\\\\s*\\\\("
      - type: contains
        values: ["return"]
      - type: not_contains
        values: ["TODO", "pass"]
"""

_CI_GATE_SCHEMAS_PY = '''"""Pydantic schema for the CI smoke gate template."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class StatusSummary(BaseModel):
    """Structured release readiness summary."""

    service: str
    status: Literal["healthy", "degraded", "down"]
    ready: bool
'''

_CI_GATE_EVAL_YAML = """suite: ci-smoke-gate
defaults:
  temperature: 0.0
  max_tokens: 256

__SYNC_BLOCK__

cases:
  - id: smoke-json-status
    prompt: >
      Return ONLY raw JSON matching StatusSummary (service, status in [healthy, degraded, down],
      ready bool) for: "checkout-api is healthy and ready for traffic."
    assertions:
      - type: json_schema
        schema: schemas.py:StatusSummary
      - type: not_contains
        values: ["```"]

  - id: smoke-tool-ping
    prompt: "Call check_health for service 'auth-service'."
    tools:
      - name: check_health
        description: Check health of a microservice.
        parameters:
          type: object
          properties:
            service: { type: string }
          required: [service]
    assertions:
      - type: tool_call
        name: check_health
        arguments:
          service: auth-service
        forbid_other_calls: true

  - id: smoke-format-command
    prompt: "Output ONLY the shell command `pytest -q` with no markdown or commentary."
    assertions:
      - type: contains
        values: ["pytest -q"]
      - type: not_contains
        values: ["```"]

  - id: smoke-regex-semver
    prompt: "Output ONLY the semantic version string 1.4.2 with nothing else."
    assertions:
      - type: regex
        pattern: "^\\\\s*\\\\d+\\\\.\\\\d+\\\\.\\\\d+\\\\s*$"

  - id: smoke-latency-budget
    prompt: "Reply with the single word OK."
    assertions:
      - type: contains
        values: ["OK"]
      - type: performance
        max_total_ms: 5000
"""

_CI_GATE_WORKFLOW_YML = """name: llmcmp Eval Gate

on:
  pull_request:
  workflow_dispatch:

jobs:
  eval-gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Set up uv
        uses: astral-sh/setup-uv@v5

      - name: Validate eval suite offline
        run: uvx llmcmp validate eval.yaml

      # Replace target below with your CI runner / Ollama / vLLM / OpenAI-compatible endpoint
      - name: Run llmcmp smoke gate
        env:
          LLMCMP_API_KEY: ${{ secrets.LLMCMP_API_KEY }}
        run: |
          uvx llmcmp run openai:local-model@http://127.0.0.1:8000/v1 \\
            --suite eval.yaml \\
            --offline \\
            -o report.md -o report.json
"""

TEMPLATES: dict[str, StarterTemplate] = {
    "default": StarterTemplate(
        name="default",
        description="Compact invoice-extraction starter (eval.yaml + schemas.py)",
        files={
            "eval.yaml": _DEFAULT_EVAL_YAML,
            "schemas.py": _DEFAULT_SCHEMAS_PY,
        },
    ),
    "json-extraction": StarterTemplate(
        name="json-extraction",
        description="Pydantic v2 structured invoice & ticket extraction with json_schema",
        files={
            "eval.yaml": _JSON_EXTRACTION_EVAL_YAML,
            "schemas.py": _JSON_EXTRACTION_SCHEMAS_PY,
        },
    ),
    "tool-calling": StarterTemplate(
        name="tool-calling",
        description="Multi-tool routing, strict typed arguments, and no-tool negative check",
        files={
            "eval.yaml": _TOOL_CALLING_EVAL_YAML,
        },
    ),
    "rag-groundedness": StarterTemplate(
        name="rag-groundedness",
        description="Local llm_judge faithfulness, citation regex, and abstention checks",
        files={
            "eval.yaml": _RAG_GROUNDEDNESS_EVAL_YAML,
        },
    ),
    "code-generation": StarterTemplate(
        name="code-generation",
        description="Python function signature regex, stub rejection, and TPS gate",
        files={
            "eval.yaml": _CODE_GEN_EVAL_YAML,
        },
    ),
    "ci-gate": StarterTemplate(
        name="ci-gate",
        description="Fast 5-case smoke suite + GitHub Actions workflow",
        files={
            "eval.yaml": _CI_GATE_EVAL_YAML,
            "schemas.py": _CI_GATE_SCHEMAS_PY,
            ".github/workflows/llmcmp.yml": _CI_GATE_WORKFLOW_YML,
        },
    ),
}


def list_templates() -> list[StarterTemplate]:
    """Return all built-in starter templates in display order."""
    return list(TEMPLATES.values())


def get_template(name: str) -> StarterTemplate:
    """Return a built-in template by name or raise ValueError listing valid names."""
    key = name.strip().lower()
    if key not in TEMPLATES:
        available = ", ".join(TEMPLATES)
        raise ValueError(f"Unknown template '{name}'. Available templates: {available}")
    return TEMPLATES[key]


def render_template_files(
    name: str,
    *,
    sync_mode: SyncMode = "offline",
    org: str = "personal",
    include_outputs: bool = False,
) -> dict[str, str]:
    """Render all files for `name` with the chosen `sync:` configuration."""
    template = get_template(name)
    sync_block = "\n".join(
        [
            "sync:",
            f"  mode: {sync_mode}",
            f"  org: {org}",
            f"  include_outputs: {'true' if include_outputs else 'false'}",
        ]
    )
    rendered: dict[str, str] = {}
    for rel_path, content in template.files.items():
        rendered[rel_path] = content.replace(_SYNC_MARKER, sync_block)
    return rendered


__all__ = [
    "TEMPLATES",
    "StarterTemplate",
    "get_template",
    "list_templates",
    "render_template_files",
]
