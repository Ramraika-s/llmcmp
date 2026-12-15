"""Privacy sanitization and cloud run upload for llmcmp."""

from __future__ import annotations

from typing import Any

import httpx
from pydantic import ValidationError

from llmcmp.auth import StoredCredentials, get_api_url
from llmcmp.models import (
    ComparisonReport,
    EvalSuite,
    StrictModel,
    SuiteRunReport,
    SyncConfig,
    SyncMode,
)


class SyncError(Exception):
    """Raised when uploading a run report to llmcmp Cloud fails."""


class SyncedRunResult(StrictModel):
    """Response returned by `POST /api/runs`."""

    id: str
    org_slug: str
    project_slug: str
    url: str


def _strip_outputs_from_cases(cases: Any) -> None:
    if not isinstance(cases, list):
        return
    for case in cases:
        if not isinstance(case, dict):
            continue
        runs = case.get("runs")
        if not isinstance(runs, list):
            continue
        for run in runs:
            if not isinstance(run, dict):
                continue
            result = run.get("result")
            if isinstance(result, dict):
                result["content"] = ""
                result["tool_calls"] = []


def sanitize_report_for_sync(
    report: SuiteRunReport | ComparisonReport,
    *,
    include_outputs: bool,
) -> dict[str, Any]:
    """Serialize a report for sync, stripping raw outputs unless `include_outputs=True`."""
    payload: dict[str, Any] = report.model_dump(mode="json")
    if include_outputs:
        return payload

    _strip_outputs_from_cases(payload.get("cases"))
    for nested_key in ("baseline", "candidate", "baseline_report", "candidate_report"):
        nested = payload.get(nested_key)
        if isinstance(nested, dict):
            _strip_outputs_from_cases(nested.get("cases"))

    return payload


def resolve_sync_settings(
    suite: EvalSuite,
    *,
    offline: bool = False,
    online: bool = False,
    org: str | None = None,
    project: str | None = None,
    include_outputs: bool | None = None,
) -> SyncConfig:
    """Resolve effective SyncConfig from CLI flags and `suite.sync`."""
    if offline and online:
        raise ValueError("Cannot pass both --offline and --online.")

    base = suite.sync or SyncConfig()
    mode: SyncMode = base.mode
    if offline:
        mode = "offline"
    elif online:
        mode = "online"

    return SyncConfig(
        mode=mode,
        org=org if org is not None else base.org,
        project=project if project is not None else base.project,
        include_outputs=(include_outputs if include_outputs is not None else base.include_outputs),
    )


def _extract_error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict):
            detail = payload.get("error") or payload.get("message")
            if isinstance(detail, str) and detail.strip():
                return detail.strip()
    except ValueError:
        pass
    text = response.text.strip()
    return text or f"HTTP {response.status_code}"


async def upload_run(
    report: SuiteRunReport | ComparisonReport,
    sync_cfg: SyncConfig,
    creds: StoredCredentials,
    *,
    client: httpx.AsyncClient | None = None,
    timeout_s: float = 30.0,
) -> SyncedRunResult:
    """Upload a sanitized run report to `POST /api/runs`."""
    base = (creds.api_url or get_api_url()).rstrip("/")
    sanitized_report = sanitize_report_for_sync(
        report,
        include_outputs=sync_cfg.include_outputs,
    )
    body = {
        "org": sync_cfg.org,
        "project": sync_cfg.project or report.suite,
        "include_outputs": sync_cfg.include_outputs,
        "report": sanitized_report,
    }
    headers = {"Authorization": f"Bearer {creds.token}"}

    async def _do_request(http: httpx.AsyncClient) -> httpx.Response:
        return await http.post(
            f"{base}/api/runs",
            headers=headers,
            json=body,
            timeout=timeout_s,
        )

    try:
        if client is not None:
            response = await _do_request(client)
        else:
            async with httpx.AsyncClient() as owned_client:
                response = await _do_request(owned_client)
    except httpx.RequestError as exc:
        raise SyncError(f"Failed to upload run to {base}: {exc}") from exc

    if response.status_code == 401:
        raise SyncError("Authentication failed (401). Run `lcmp auth login` to refresh your token.")
    if response.status_code == 403:
        raise SyncError(f"Permission denied (403): {_extract_error_detail(response)}")
    if response.status_code == 413:
        raise SyncError("Report exceeds the 2 MB upload limit (413). Retry without --with-outputs.")
    if response.status_code not in (200, 201):
        raise SyncError(
            f"Run upload failed ({response.status_code}): {_extract_error_detail(response)}"
        )

    try:
        return SyncedRunResult.model_validate(response.json())
    except (ValueError, ValidationError) as exc:
        raise SyncError(f"Invalid response from {base}/api/runs: {exc}") from exc


__all__ = [
    "SyncError",
    "SyncedRunResult",
    "resolve_sync_settings",
    "sanitize_report_for_sync",
    "upload_run",
]
