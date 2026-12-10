"""Typer CLI entry point for quantdiff (`quantdiff` / `qd`)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskID, TextColumn

from quantdiff import __version__
from quantdiff.assertions import UnknownAssertionError
from quantdiff.diff import compare_reports
from quantdiff.loader import (
    ConfigLoadError,
    load_suite,
    resolve_judge_target,
    resolve_suite_schemas,
    resolve_target,
)
from quantdiff.models import CaseSummary, ModelTarget
from quantdiff.report import (
    export_comparison_html,
    export_comparison_markdown,
    export_report_json,
    export_suite_html,
    export_suite_markdown,
    render_comparison_report,
    render_suite_report,
    write_report_file,
)
from quantdiff.runner import run_comparison, run_suite, suite_requires_judge

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_ERROR = 2

DEFAULT_INIT_DIR = Path(".")
DEFAULT_SUITE_PATH = Path("eval.yaml")

_STARTER_SCHEMAS_PY = '''"""Pydantic output schemas for quantdiff evaluation cases."""

from pydantic import BaseModel


class Invoice(BaseModel):
    """Structured invoice extraction contract."""

    vendor: str
    total: float
    currency: str = "USD"
'''

_STARTER_EVAL_YAML = """suite: invoice-extraction
defaults:
  temperature: 0.0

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

app = typer.Typer(
    name="quantdiff",
    help="Pytest for Local AI — regression testing and quantization diffing CLI.",
    no_args_is_help=True,
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"quantdiff {__version__}")
        raise typer.Exit(EXIT_OK)


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show quantdiff version and exit.",
        ),
    ] = False,
) -> None:
    """Pytest for Local AI — regression testing and quantization diffing CLI."""
    del version


def _error_console() -> Console:
    return Console(stderr=True)


@app.command()
def init(
    directory: Annotated[
        Path,
        typer.Argument(help="Directory in which to scaffold eval.yaml and schemas.py."),
    ] = DEFAULT_INIT_DIR,
    force: Annotated[
        bool,
        typer.Option("--force", "-f", help="Overwrite existing eval.yaml or schemas.py."),
    ] = False,
) -> None:
    """Scaffold starter eval.yaml and schemas.py files."""
    err = _error_console()
    eval_path = directory / "eval.yaml"
    schemas_path = directory / "schemas.py"

    existing = [p for p in (eval_path, schemas_path) if p.exists()]
    if existing and not force:
        names = ", ".join(str(p) for p in existing)
        err.print(f"[red]Refusing to overwrite existing file(s): {names}. Use --force.[/red]")
        raise typer.Exit(EXIT_ERROR)

    directory.mkdir(parents=True, exist_ok=True)
    schemas_path.write_text(_STARTER_SCHEMAS_PY, encoding="utf-8")
    eval_path.write_text(_STARTER_EVAL_YAML, encoding="utf-8")
    Console().print(f"Created [bold]{eval_path}[/bold] and [bold]{schemas_path}[/bold].")


@app.command()
def run(
    target: Annotated[
        str,
        typer.Argument(help="Named YAML target or shorthand (e.g. ollama:llama3.2:3b)."),
    ],
    suite: Annotated[
        Path,
        typer.Option("--suite", "-s", help="Path to eval.yaml suite file."),
    ] = DEFAULT_SUITE_PATH,
    runs: Annotated[
        int,
        typer.Option("--runs", "-n", min=1, help="Number of runs per test case."),
    ] = 1,
    concurrency: Annotated[
        int,
        typer.Option("--concurrency", "-c", min=1, help="Max concurrent inference requests."),
    ] = 1,
    no_warmup: Annotated[
        bool,
        typer.Option("--no-warmup", help="Skip 1-token warmup request before timed cases."),
    ] = False,
    judge: Annotated[
        str | None,
        typer.Option("--judge", "-j", help="Judge target override (YAML alias or backend:model)."),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            "-o",
            help="Write report to file: Markdown (default), .html, or .json.",
        ),
    ] = None,
) -> None:
    """Run an evaluation suite against a single target model."""
    err = _error_console()
    try:
        loaded_suite = load_suite(suite)
        resolved_target = resolve_target(target, suite=loaded_suite)
        resolved_judge = resolve_judge_target(loaded_suite, cli_override=judge)
        schemas = resolve_suite_schemas(loaded_suite, suite)
    except ConfigLoadError as exc:
        err.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(EXIT_ERROR) from exc

    if suite_requires_judge(loaded_suite) and resolved_judge is None:
        err.print(
            "[red]Error:[/red] Suite contains `llm_judge` assertions, but no judge target is "
            "configured. Set `judge:` in eval.yaml or pass `--judge <backend:model>`."
        )
        raise typer.Exit(EXIT_ERROR)

    judge_temp = loaded_suite.judge.temperature if loaded_suite.judge is not None else 0.0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        console=err,
        transient=True,
    ) as progress:
        task_id = progress.add_task(
            f"Running {resolved_target.display_name}",
            total=len(loaded_suite.cases),
        )

        def _on_case(
            cb_target: ModelTarget,
            summary: CaseSummary,
            completed: int,
            total: int,
        ) -> None:
            del cb_target, summary, total
            progress.update(task_id, completed=completed)

        try:
            report = asyncio.run(
                run_suite(
                    loaded_suite,
                    resolved_target,
                    schemas=schemas,
                    runs_per_case=runs,
                    concurrency=concurrency,
                    warmup=not no_warmup,
                    judge_target=resolved_judge,
                    judge_temperature=judge_temp,
                    on_case_complete=_on_case,
                )
            )
        except UnknownAssertionError as exc:
            err.print(f"[red]Error:[/red] {exc}")
            raise typer.Exit(EXIT_ERROR) from exc

    render_suite_report(report)

    if out is not None:
        suffix = out.suffix.lower()
        if suffix == ".json":
            content = export_report_json(report)
        elif suffix in {".html", ".htm"}:
            content = export_suite_html(report)
        else:
            content = export_suite_markdown(report)
        write_report_file(out, content)
        err.print(f"Saved report to {out}")

    raise typer.Exit(EXIT_OK if report.pass_rate == 1.0 else EXIT_FAILED)


@app.command()
def compare(
    baseline: Annotated[
        str,
        typer.Argument(help="Baseline target (YAML alias or backend:model[@url])."),
    ],
    candidate: Annotated[
        str,
        typer.Argument(help="Candidate target (YAML alias or backend:model[@url])."),
    ],
    suite: Annotated[
        Path,
        typer.Option("--suite", "-s", help="Path to eval.yaml suite file."),
    ] = DEFAULT_SUITE_PATH,
    runs: Annotated[
        int,
        typer.Option("--runs", "-n", min=1, help="Number of runs per test case."),
    ] = 1,
    concurrency: Annotated[
        int,
        typer.Option("--concurrency", "-c", min=1, help="Max concurrent inference requests."),
    ] = 1,
    no_warmup: Annotated[
        bool,
        typer.Option("--no-warmup", help="Skip 1-token warmup request before timed cases."),
    ] = False,
    judge: Annotated[
        str | None,
        typer.Option("--judge", "-j", help="Judge target override (YAML alias or backend:model)."),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            "-o",
            help="Write diff report to file: Markdown (default), .html, or .json.",
        ),
    ] = None,
    strict: Annotated[
        bool,
        typer.Option(
            "--strict",
            help="Exit non-zero if candidate has any failing case even with zero regressions.",
        ),
    ] = False,
) -> None:
    """Compare a baseline target against a candidate target on the same suite."""
    err = _error_console()
    try:
        loaded_suite = load_suite(suite)
        baseline_target = resolve_target(baseline, suite=loaded_suite)
        candidate_target = resolve_target(candidate, suite=loaded_suite)
        resolved_judge = resolve_judge_target(loaded_suite, cli_override=judge)
        schemas = resolve_suite_schemas(loaded_suite, suite)
    except ConfigLoadError as exc:
        err.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(EXIT_ERROR) from exc

    if suite_requires_judge(loaded_suite) and resolved_judge is None:
        err.print(
            "[red]Error:[/red] Suite contains `llm_judge` assertions, but no judge target is "
            "configured. Set `judge:` in eval.yaml or pass `--judge <backend:model>`."
        )
        raise typer.Exit(EXIT_ERROR)

    judge_temp = loaded_suite.judge.temperature if loaded_suite.judge is not None else 0.0

    total_cases = len(loaded_suite.cases)
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        console=err,
        transient=True,
    ) as progress:
        base_task: TaskID = progress.add_task(
            f"Baseline {baseline_target.display_name}",
            total=total_cases,
        )
        cand_task: TaskID = progress.add_task(
            f"Candidate {candidate_target.display_name}",
            total=total_cases,
        )

        def _on_case(
            cb_target: ModelTarget,
            summary: CaseSummary,
            completed: int,
            total: int,
        ) -> None:
            del summary, total
            target_task = base_task if cb_target == baseline_target else cand_task
            progress.update(target_task, completed=completed)

        try:
            base_report, cand_report = asyncio.run(
                run_comparison(
                    loaded_suite,
                    baseline_target,
                    candidate_target,
                    schemas=schemas,
                    runs_per_case=runs,
                    concurrency=concurrency,
                    warmup=not no_warmup,
                    judge_target=resolved_judge,
                    judge_temperature=judge_temp,
                    on_case_complete=_on_case,
                )
            )
        except UnknownAssertionError as exc:
            err.print(f"[red]Error:[/red] {exc}")
            raise typer.Exit(EXIT_ERROR) from exc

    comparison = compare_reports(base_report, cand_report)
    render_comparison_report(comparison)

    if out is not None:
        suffix = out.suffix.lower()
        if suffix == ".json":
            content = export_report_json(comparison)
        elif suffix in {".html", ".htm"}:
            content = export_comparison_html(comparison)
        else:
            content = export_comparison_markdown(comparison)
        write_report_file(out, content)
        err.print(f"Saved comparison report to {out}")

    failed = comparison.regressions > 0 or (strict and cand_report.pass_rate < 1.0)
    raise typer.Exit(EXIT_FAILED if failed else EXIT_OK)


__all__ = [
    "EXIT_ERROR",
    "EXIT_FAILED",
    "EXIT_OK",
    "app",
    "compare",
    "init",
    "run",
]
