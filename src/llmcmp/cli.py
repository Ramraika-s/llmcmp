"""Typer CLI entry point for llmcmp (`llmcmp` / `lcmp`)."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape as escape_markup
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskID, TextColumn
from rich.table import Table

from llmcmp import __version__
from llmcmp.assertions import UnknownAssertionError
from llmcmp.auth import (
    DEFAULT_API_URL,
    AuthError,
    AuthIdentity,
    StoredCredentials,
    clear_credentials,
    get_api_url,
    get_credentials_path,
    load_credentials,
    login_with_browser,
    login_with_password,
    save_credentials,
    verify_token,
)
from llmcmp.card import (
    export_comparison_png,
    export_comparison_svg,
    export_suite_png,
    export_suite_svg,
    write_binary_file,
)
from llmcmp.diff import compare_reports
from llmcmp.loader import (
    ConfigLoadError,
    load_suite,
    resolve_judge_target,
    resolve_suite_schemas,
    resolve_target,
)
from llmcmp.models import (
    CaseSummary,
    ComparisonReport,
    ModelTarget,
    SuiteRunReport,
    SyncConfig,
    SyncMode,
)
from llmcmp.preflight import PreflightCheckResult, run_preflight
from llmcmp.report import (
    export_comparison_html,
    export_comparison_markdown,
    export_report_json,
    export_suite_html,
    export_suite_markdown,
    render_comparison_report,
    render_suite_report,
    write_report_file,
)
from llmcmp.runner import run_comparison, run_suite, suite_requires_judge
from llmcmp.sync import SyncError, resolve_sync_settings, upload_run

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_ERROR = 2

DEFAULT_INIT_DIR = Path(".")
DEFAULT_SUITE_PATH = Path("eval.yaml")

_STARTER_SCHEMAS_PY = '''"""Pydantic output schemas for llmcmp evaluation cases."""

from pydantic import BaseModel


class Invoice(BaseModel):
    """Structured invoice extraction contract."""

    vendor: str
    total: float
    currency: str = "USD"
'''

_STARTER_EVAL_YAML_TEMPLATE = """suite: invoice-extraction
defaults:
  temperature: 0.0

sync:
  mode: {mode}
  org: {org}
  include_outputs: {include_outputs}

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

WEBSITE_URL = f"{DEFAULT_API_URL}/"

app = typer.Typer(
    name="llmcmp",
    help="Pytest for Local AI — regression testing and quantization diffing CLI.",
    epilog=f"Inspect offline or sync runs at {WEBSITE_URL}",
    no_args_is_help=True,
    add_completion=False,
)

auth_app = typer.Typer(
    name="auth",
    help="Manage llmcmp Cloud authentication.",
    no_args_is_help=True,
)
app.add_typer(auth_app, name="auth")


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"llmcmp {__version__}")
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
            help="Show llmcmp version and exit.",
        ),
    ] = False,
) -> None:
    """Pytest for Local AI — regression testing and quantization diffing CLI."""
    del version


def _error_console() -> Console:
    return Console(stderr=True)


def _format_preflight_meta(res: PreflightCheckResult) -> str:
    parts: list[str] = []
    if res.quantization:
        parts.append(res.quantization)
    if res.parameter_size:
        parts.append(res.parameter_size)
    if res.context_length is not None:
        parts.append(f"ctx={res.context_length}")
    parts.append(f"{res.latency_ms:.0f} ms")
    return ", ".join(parts)


def _run_cli_preflight(targets: Sequence[ModelTarget], err: Console) -> None:
    results = asyncio.run(run_preflight(targets))
    any_failed = False
    for res in results:
        name = escape_markup(res.target.display_name)
        if res.ok:
            meta = escape_markup(_format_preflight_meta(res))
            err.print(f"[green]✓[/green] {name} [dim]({meta})[/dim]")
            for warning in res.warnings:
                err.print(f"  [yellow]![/yellow] {escape_markup(warning)}")
        else:
            any_failed = True
            detail = escape_markup(res.error or "Unknown pre-flight error")
            err.print(f"[red]✗[/red] {name} — [red]{detail}[/red]")

    if any_failed:
        raise typer.Exit(EXIT_ERROR)


def _write_exports(
    report: SuiteRunReport | ComparisonReport,
    out_paths: Sequence[Path],
    err: Console,
    *,
    label: str = "report",
) -> None:
    is_comparison = isinstance(report, ComparisonReport)
    for out_path in out_paths:
        suffix = out_path.suffix.lower()
        if suffix == ".json":
            write_report_file(out_path, export_report_json(report))
        elif suffix in {".html", ".htm"}:
            html_content = (
                export_comparison_html(report) if is_comparison else export_suite_html(report)
            )
            write_report_file(out_path, html_content)
        elif suffix == ".svg":
            svg_content = (
                export_comparison_svg(report) if is_comparison else export_suite_svg(report)
            )
            write_report_file(out_path, svg_content)
        elif suffix == ".png":
            png_bytes = export_comparison_png(report) if is_comparison else export_suite_png(report)
            write_binary_file(out_path, png_bytes)
        else:
            md_content = (
                export_comparison_markdown(report)
                if is_comparison
                else export_suite_markdown(report)
            )
            write_report_file(out_path, md_content)
        err.print(f"Saved {label} to {out_path}")


def _handle_post_run_sync(
    report: SuiteRunReport | ComparisonReport,
    sync_cfg: SyncConfig,
    err: Console,
) -> None:
    if sync_cfg.mode != "online":
        err.print(f"[dim]Inspect offline or sync runs at {WEBSITE_URL}[/dim]")
        return

    try:
        creds = load_credentials()
    except AuthError as exc:
        err.print(f"[yellow]! Sync skipped: {escape_markup(str(exc))}[/yellow]")
        return

    if creds is None:
        err.print(
            "[yellow]! Online sync enabled but not logged in. "
            "Run 'lcmp auth login' or pass --offline.[/yellow]"
        )
        return

    try:
        synced = asyncio.run(upload_run(report, sync_cfg, creds))
    except SyncError as exc:
        err.print(f"[yellow]! Sync failed: {escape_markup(str(exc))}[/yellow]")
        return

    err.print(f"[green]✓[/green] Synced run to {escape_markup(synced.url)}")


def _perform_interactive_login(
    *,
    browser: bool = False,
    token: str | None = None,
    email: str | None = None,
    no_browser_open: bool = False,
) -> tuple[StoredCredentials, AuthIdentity]:
    out = Console()
    err = _error_console()
    api_url = get_api_url()

    mode_flags = sum([bool(browser), token is not None, email is not None])
    if mode_flags > 1:
        err.print("[red]Error:[/red] Pass at most one of --browser, --token, or --email.")
        raise typer.Exit(EXIT_ERROR)

    selected_mode: str
    if browser:
        selected_mode = "browser"
    elif token is not None:
        selected_mode = "token"
    elif email is not None:
        selected_mode = "email"
    else:
        out.print("[bold]Choose authentication method:[/bold]")
        out.print("  [1] Browser login (GitHub / Google / Email — recommended)")
        out.print("  [2] Email & password in terminal")
        out.print("  [3] Paste API token")
        choice = typer.prompt("Selection", default="1").strip()
        if choice == "1":
            selected_mode = "browser"
        elif choice == "2":
            selected_mode = "email"
        elif choice == "3":
            selected_mode = "token"
        else:
            err.print(f"[red]Error:[/red] Invalid selection '{escape_markup(choice)}'.")
            raise typer.Exit(EXIT_ERROR)

    try:
        if selected_mode == "token":
            raw_token = (
                token
                if token is not None
                else typer.prompt("API token (lcmp_live_...)", hide_input=True)
            ).strip()
            if not raw_token:
                raise AuthError("API token cannot be empty.")
            identity = asyncio.run(verify_token(raw_token, api_url=api_url))
            personal_org = next(
                (org.slug for org in identity.organizations if org.is_personal),
                "personal",
            )
            creds = StoredCredentials(
                token=raw_token,
                email=identity.email,
                api_url=api_url,
                default_org=personal_org,
            )
        elif selected_mode == "email":
            resolved_email = (email if email is not None else typer.prompt("Email")).strip()
            password = typer.prompt("Password", hide_input=True)
            creds = asyncio.run(login_with_password(resolved_email, password, api_url=api_url))
            identity = asyncio.run(verify_token(creds.token, api_url=api_url))
        else:

            def _print_url(url: str) -> None:
                out.print(f"Open this URL to authorize the CLI:\n  [cyan]{url}[/cyan]")

            creds = asyncio.run(
                login_with_browser(
                    api_url=api_url,
                    open_browser=not no_browser_open,
                    on_url=_print_url,
                )
            )
            identity = asyncio.run(verify_token(creds.token, api_url=api_url))
    except AuthError as exc:
        err.print(f"[red]Error:[/red] {escape_markup(str(exc))}")
        raise typer.Exit(EXIT_FAILED) from exc

    saved_path = save_credentials(creds)
    out.print(f"[green]✓[/green] Authenticated as [bold]{escape_markup(identity.email)}[/bold]")
    if identity.organizations:
        org_list = ", ".join(org.slug for org in identity.organizations)
        out.print(f"  Organizations: [cyan]{escape_markup(org_list)}[/cyan]")
    out.print(f"  Credentials saved to: [dim]{escape_markup(str(saved_path))}[/dim]")
    return creds, identity


@auth_app.command("login")
def auth_login(
    browser: Annotated[
        bool,
        typer.Option("--browser", help="Authenticate via browser OAuth / session."),
    ] = False,
    token: Annotated[
        str | None,
        typer.Option("--token", help="Authenticate using an existing lcmp_live_ token."),
    ] = None,
    email: Annotated[
        str | None,
        typer.Option("--email", help="Authenticate with email & password in terminal."),
    ] = None,
    no_browser_open: Annotated[
        bool,
        typer.Option("--no-browser-open", help="Print the login URL without opening a browser."),
    ] = False,
) -> None:
    """Sign in to llmcmp Cloud and store a CLI token locally."""
    _perform_interactive_login(
        browser=browser,
        token=token,
        email=email,
        no_browser_open=no_browser_open,
    )
    raise typer.Exit(EXIT_OK)


def _render_auth_status() -> None:
    out = Console()
    err = _error_console()

    env_key_set = bool((os.environ.get("LLMCMP_API_KEY") or "").strip())
    source = "LLMCMP_API_KEY env var" if env_key_set else str(get_credentials_path())

    try:
        creds = load_credentials()
    except AuthError as exc:
        err.print(f"[red]Error:[/red] {escape_markup(str(exc))}")
        raise typer.Exit(EXIT_FAILED) from exc

    if creds is None:
        err.print(
            "[yellow]Not logged in.[/yellow] Run [bold]lcmp auth login[/bold] "
            "or set [bold]LLMCMP_API_KEY[/bold]."
        )
        raise typer.Exit(EXIT_FAILED)

    try:
        identity = asyncio.run(verify_token(creds.token, api_url=creds.api_url))
    except AuthError as exc:
        err.print(f"[red]Error:[/red] {escape_markup(str(exc))}")
        raise typer.Exit(EXIT_FAILED) from exc

    out.print(f"[green]✓[/green] Logged in as [bold]{escape_markup(identity.email)}[/bold]")
    out.print(f"  API URL: [cyan]{escape_markup(creds.api_url)}[/cyan]")
    out.print(f"  Source:  [dim]{escape_markup(source)}[/dim]")

    if identity.organizations:
        table = Table(title="Organizations", show_header=True, header_style="bold")
        table.add_column("Slug", style="cyan")
        table.add_column("Name")
        table.add_column("Role")
        table.add_column("Type", style="dim")
        for org in identity.organizations:
            table.add_row(
                org.slug,
                org.name,
                org.role,
                "personal" if org.is_personal else "team",
            )
        out.print(table)


@auth_app.command("status")
def auth_status() -> None:
    """Show the currently authenticated user and organizations."""
    _render_auth_status()
    raise typer.Exit(EXIT_OK)


@auth_app.command("whoami")
def auth_whoami() -> None:
    """Alias for `lcmp auth status`."""
    _render_auth_status()
    raise typer.Exit(EXIT_OK)


@auth_app.command("logout")
def auth_logout() -> None:
    """Remove locally stored llmcmp Cloud credentials."""
    out = Console()
    removed = clear_credentials()
    if removed:
        creds_path = escape_markup(str(get_credentials_path()))
        out.print(f"[green]✓[/green] Removed credentials at {creds_path}.")
    else:
        out.print("No stored credentials file found.")

    if (os.environ.get("LLMCMP_API_KEY") or "").strip():
        out.print("[yellow]Note:[/yellow] LLMCMP_API_KEY is still set in your environment.")

    raise typer.Exit(EXIT_OK)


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
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Configure suite for local-only offline mode."),
    ] = False,
    online: Annotated[
        bool,
        typer.Option("--online", help="Configure suite to sync runs to llmcmp Cloud."),
    ] = False,
    org: Annotated[
        str,
        typer.Option("--org", help="Default organization slug for online sync."),
    ] = "personal",
    with_outputs: Annotated[
        bool,
        typer.Option("--with-outputs", help="Include raw model outputs when syncing runs."),
    ] = False,
) -> None:
    """Scaffold starter eval.yaml and schemas.py files."""
    err = _error_console()
    out = Console()

    if offline and online:
        err.print("[red]Error:[/red] Cannot pass both --offline and --online.")
        raise typer.Exit(EXIT_ERROR)

    eval_path = directory / "eval.yaml"
    schemas_path = directory / "schemas.py"

    existing = [p for p in (eval_path, schemas_path) if p.exists()]
    if existing and not force:
        names = ", ".join(str(p) for p in existing)
        err.print(f"[red]Refusing to overwrite existing file(s): {names}. Use --force.[/red]")
        raise typer.Exit(EXIT_ERROR)

    sync_mode: SyncMode
    if offline:
        sync_mode = "offline"
    elif online:
        sync_mode = "online"
    elif sys.stdin.isatty():
        out.print(
            "Choose sync mode — [1] Offline (local-only, default) "
            f"or [2] Online (sync runs to {DEFAULT_API_URL})"
        )
        choice = typer.prompt("Selection", default="1").strip()
        if choice == "2":
            sync_mode = "online"
        elif choice == "1":
            sync_mode = "offline"
        else:
            err.print(f"[red]Error:[/red] Invalid selection '{escape_markup(choice)}'.")
            raise typer.Exit(EXIT_ERROR)
    else:
        sync_mode = "offline"

    eval_yaml = _STARTER_EVAL_YAML_TEMPLATE.format(
        mode=sync_mode,
        org=org,
        include_outputs="true" if with_outputs else "false",
    )

    directory.mkdir(parents=True, exist_ok=True)
    schemas_path.write_text(_STARTER_SCHEMAS_PY, encoding="utf-8")
    eval_path.write_text(eval_yaml, encoding="utf-8")
    out.print(
        f"Created [bold]{eval_path}[/bold] and [bold]{schemas_path}[/bold] "
        f"(sync mode: [cyan]{sync_mode}[/cyan])."
    )

    if sync_mode == "online" and sys.stdin.isatty():
        existing_creds = None
        try:
            existing_creds = load_credentials()
        except AuthError:
            existing_creds = None
        if existing_creds is None and typer.confirm(
            "No llmcmp Cloud credentials found. Sign in now?",
            default=True,
        ):
            _perform_interactive_login()

    out.print(
        f"Next: run [bold]lcmp run ollama:llama3.2:3b[/bold] or inspect reports at {WEBSITE_URL}"
    )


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
    no_preflight: Annotated[
        bool,
        typer.Option("--no-preflight", help="Skip pre-flight server and model checks."),
    ] = False,
    judge: Annotated[
        str | None,
        typer.Option("--judge", "-j", help="Judge target override (YAML alias or backend:model)."),
    ] = None,
    out: Annotated[
        list[Path] | None,
        typer.Option(
            "--out",
            "-o",
            help="Write report to file (repeatable): .md (default), .html, .svg, .png, or .json.",
        ),
    ] = None,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Keep run strictly local and skip cloud sync."),
    ] = False,
    online: Annotated[
        bool,
        typer.Option("--online", help="Sync run summary to llmcmp Cloud."),
    ] = False,
    org: Annotated[
        str | None,
        typer.Option("--org", help="Target organization slug for cloud sync."),
    ] = None,
    project: Annotated[
        str | None,
        typer.Option("--project", help="Target project slug for cloud sync."),
    ] = None,
    with_outputs: Annotated[
        bool,
        typer.Option("--with-outputs", help="Include raw model outputs when syncing."),
    ] = False,
    no_outputs: Annotated[
        bool,
        typer.Option("--no-outputs", help="Strip raw model outputs when syncing."),
    ] = False,
) -> None:
    """Run an evaluation suite against a single target model."""
    err = _error_console()
    if (offline and online) or (with_outputs and no_outputs):
        err.print("[red]Error:[/red] Conflicting sync flags provided.")
        raise typer.Exit(EXIT_ERROR)

    include_outputs_override: bool | None = (
        True if with_outputs else (False if no_outputs else None)
    )

    try:
        loaded_suite = load_suite(suite)
        resolved_target = resolve_target(target, suite=loaded_suite)
        resolved_judge = resolve_judge_target(loaded_suite, cli_override=judge)
        schemas = resolve_suite_schemas(loaded_suite, suite)
        sync_cfg = resolve_sync_settings(
            loaded_suite,
            offline=offline,
            online=online,
            org=org,
            project=project,
            include_outputs=include_outputs_override,
        )
    except (ConfigLoadError, ValueError) as exc:
        err.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(EXIT_ERROR) from exc

    if suite_requires_judge(loaded_suite) and resolved_judge is None:
        err.print(
            "[red]Error:[/red] Suite contains `llm_judge` assertions, but no judge target is "
            "configured. Set `judge:` in eval.yaml or pass `--judge <backend:model>`."
        )
        raise typer.Exit(EXIT_ERROR)

    judge_temp = loaded_suite.judge.temperature if loaded_suite.judge is not None else 0.0

    if not no_preflight:
        targets_to_check = [resolved_target]
        if resolved_judge is not None:
            targets_to_check.append(resolved_judge)
        _run_cli_preflight(targets_to_check, err)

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
    _write_exports(report, out or [], err, label="report")
    _handle_post_run_sync(report, sync_cfg, err)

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
    no_preflight: Annotated[
        bool,
        typer.Option("--no-preflight", help="Skip pre-flight server and model checks."),
    ] = False,
    judge: Annotated[
        str | None,
        typer.Option("--judge", "-j", help="Judge target override (YAML alias or backend:model)."),
    ] = None,
    out: Annotated[
        list[Path] | None,
        typer.Option(
            "--out",
            "-o",
            help=(
                "Write diff report to file (repeatable): "
                ".md (default), .html, .svg, .png, or .json."
            ),
        ),
    ] = None,
    strict: Annotated[
        bool,
        typer.Option(
            "--strict",
            help="Exit non-zero if candidate has any failing case even with zero regressions.",
        ),
    ] = False,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Keep comparison strictly local and skip cloud sync."),
    ] = False,
    online: Annotated[
        bool,
        typer.Option("--online", help="Sync comparison summary to llmcmp Cloud."),
    ] = False,
    org: Annotated[
        str | None,
        typer.Option("--org", help="Target organization slug for cloud sync."),
    ] = None,
    project: Annotated[
        str | None,
        typer.Option("--project", help="Target project slug for cloud sync."),
    ] = None,
    with_outputs: Annotated[
        bool,
        typer.Option("--with-outputs", help="Include raw model outputs when syncing."),
    ] = False,
    no_outputs: Annotated[
        bool,
        typer.Option("--no-outputs", help="Strip raw model outputs when syncing."),
    ] = False,
) -> None:
    """Compare a baseline target against a candidate target on the same suite."""
    err = _error_console()
    if (offline and online) or (with_outputs and no_outputs):
        err.print("[red]Error:[/red] Conflicting sync flags provided.")
        raise typer.Exit(EXIT_ERROR)

    include_outputs_override: bool | None = (
        True if with_outputs else (False if no_outputs else None)
    )

    try:
        loaded_suite = load_suite(suite)
        baseline_target = resolve_target(baseline, suite=loaded_suite)
        candidate_target = resolve_target(candidate, suite=loaded_suite)
        resolved_judge = resolve_judge_target(loaded_suite, cli_override=judge)
        schemas = resolve_suite_schemas(loaded_suite, suite)
        sync_cfg = resolve_sync_settings(
            loaded_suite,
            offline=offline,
            online=online,
            org=org,
            project=project,
            include_outputs=include_outputs_override,
        )
    except (ConfigLoadError, ValueError) as exc:
        err.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(EXIT_ERROR) from exc

    if suite_requires_judge(loaded_suite) and resolved_judge is None:
        err.print(
            "[red]Error:[/red] Suite contains `llm_judge` assertions, but no judge target is "
            "configured. Set `judge:` in eval.yaml or pass `--judge <backend:model>`."
        )
        raise typer.Exit(EXIT_ERROR)

    judge_temp = loaded_suite.judge.temperature if loaded_suite.judge is not None else 0.0

    if not no_preflight:
        targets_to_check = [baseline_target, candidate_target]
        if resolved_judge is not None:
            targets_to_check.append(resolved_judge)
        _run_cli_preflight(targets_to_check, err)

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
    _write_exports(comparison, out or [], err, label="comparison report")
    _handle_post_run_sync(comparison, sync_cfg, err)

    failed = comparison.regressions > 0 or (strict and cand_report.pass_rate < 1.0)
    raise typer.Exit(EXIT_FAILED if failed else EXIT_OK)


@app.command()
def render(
    report_json: Annotated[
        Path,
        typer.Argument(
            help="Path to a saved llmcmp JSON report (SuiteRunReport or ComparisonReport)."
        ),
    ],
    out: Annotated[
        list[Path] | None,
        typer.Option(
            "--out",
            "-o",
            help="Write report to file (repeatable): .md (default), .html, .svg, .png, or .json.",
        ),
    ] = None,
) -> None:
    """Render or export a saved JSON report offline without contacting any inference server."""
    err = _error_console()
    try:
        raw_text = report_json.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
        if not isinstance(payload, dict):
            err.print(
                f"[red]Error:[/red] Report JSON in {escape_markup(str(report_json))} "
                "must be a JSON object."
            )
            raise typer.Exit(EXIT_ERROR)
        report: SuiteRunReport | ComparisonReport = (
            ComparisonReport.model_validate(payload)
            if "case_diffs" in payload
            else SuiteRunReport.model_validate(payload)
        )
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        err.print(
            f"[red]Error:[/red] Failed to load report from "
            f"{escape_markup(str(report_json))}: {escape_markup(str(exc))}"
        )
        raise typer.Exit(EXIT_ERROR) from exc

    if out:
        _write_exports(report, out, err, label="report")
    elif isinstance(report, ComparisonReport):
        render_comparison_report(report)
    else:
        render_suite_report(report)

    raise typer.Exit(EXIT_OK)


__all__ = [
    "EXIT_ERROR",
    "EXIT_FAILED",
    "EXIT_OK",
    "app",
    "auth_app",
    "compare",
    "init",
    "render",
    "run",
]
