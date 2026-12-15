"""Unit tests for llmcmp.auth and llmcmp.sync (100% mocked, zero live network calls)."""

from __future__ import annotations

import os
import stat
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import httpx
import pytest
import respx

from llmcmp.auth import (
    DEFAULT_API_URL,
    AuthError,
    StoredCredentials,
    clear_credentials,
    get_credentials_path,
    load_credentials,
    login_with_browser,
    login_with_password,
    save_credentials,
    verify_token,
)
from llmcmp.models import (
    AssertionOutcome,
    BackendKind,
    CaseDiff,
    CaseRunResult,
    CaseSummary,
    ComparisonReport,
    ContainsAssertion,
    DiffStatus,
    EvalSuite,
    ModelTarget,
    RunResult,
    RunTimings,
    SuiteRunReport,
    SyncConfig,
    TestCase,
    ToolCall,
)
from llmcmp.sync import (
    SyncError,
    resolve_sync_settings,
    sanitize_report_for_sync,
    upload_run,
)


def _sample_target(alias: str = "ollama-q4") -> ModelTarget:
    return ModelTarget(
        backend=BackendKind.OLLAMA,
        model="llama3.2:3b",
        base_url="http://127.0.0.1:11434",
        alias=alias,
    )


def _sample_suite_report() -> SuiteRunReport:
    return SuiteRunReport(
        suite="quant-bench",
        target=_sample_target(),
        runs_per_case=1,
        pass_rate=1.0,
        median_tps=52.0,
        median_ttft_ms=140.0,
        cases=[
            CaseSummary(
                case_id="case-1",
                pass_rate=1.0,
                passed=True,
                median_tps=52.0,
                median_ttft_ms=140.0,
                median_total_ms=800.0,
                runs=[
                    CaseRunResult(
                        run_index=0,
                        passed=True,
                        result=RunResult(
                            content="SECRET RAW MODEL OUTPUT",
                            tool_calls=[
                                ToolCall(
                                    name="lookup_secret",
                                    arguments={"api_key": "sk-123"},
                                    raw_arguments='{"api_key":"sk-123"}',
                                )
                            ],
                            timings=RunTimings(
                                ttft_ms=140.0,
                                total_ms=800.0,
                                tokens_per_sec=52.0,
                            ),
                        ),
                        outcomes=[
                            AssertionOutcome(
                                assertion_type="contains",
                                passed=True,
                                message="Matched expected term",
                                score=1.0,
                            )
                        ],
                    )
                ],
            )
        ],
    )


def _sample_comparison_report() -> ComparisonReport:
    base = _sample_target("q8")
    cand = _sample_target("q4")
    return ComparisonReport(
        suite="quant-bench",
        baseline_target=base,
        candidate_target=cand,
        runs_per_case=1,
        baseline_pass_rate=1.0,
        candidate_pass_rate=1.0,
        pass_rate_delta=0.0,
        unchanged_pass=1,
        case_diffs=[
            CaseDiff(
                case_id="case-1",
                status=DiffStatus.UNCHANGED_PASS,
                baseline_passed=True,
                candidate_passed=True,
                baseline_pass_rate=1.0,
                candidate_pass_rate=1.0,
                baseline_tps=40.0,
                candidate_tps=52.0,
                tps_delta_pct=30.0,
            )
        ],
    )


def test_credentials_save_load_clear_and_env_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Credentials persist with 0o600 permissions and LLMCMP_API_KEY overrides file."""
    monkeypatch.setenv("LLMCMP_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv("LLMCMP_API_KEY", raising=False)

    assert load_credentials() is None
    creds = StoredCredentials(
        token="lcmp_live_abcdef0123456789abcdef0123456789",
        email="dev@example.com",
        api_url=DEFAULT_API_URL,
        default_org="personal-1234",
    )
    saved_path = save_credentials(creds)
    assert saved_path == get_credentials_path()
    assert saved_path.is_file()

    if os.name == "posix":
        mode = stat.S_IMODE(saved_path.stat().st_mode)
        assert mode == 0o600

    loaded = load_credentials()
    assert loaded == creds

    monkeypatch.setenv("LLMCMP_API_KEY", "lcmp_live_env_override_token")
    env_loaded = load_credentials()
    assert env_loaded is not None
    assert env_loaded.token == "lcmp_live_env_override_token"

    assert clear_credentials() is True
    assert clear_credentials() is False


async def test_verify_token_and_login_with_password(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """verify_token and login_with_password parse responses and raise AuthError on 401."""
    api_url = "https://mock.llmcmp.test"
    monkeypatch.setenv("LLMCMP_API_URL", api_url)

    with respx.mock(assert_all_called=True) as router:
        router.get(f"{api_url}/api/auth/me").mock(
            side_effect=[
                httpx.Response(
                    200,
                    json={
                        "user_id": "u-1",
                        "email": "dev@example.com",
                        "organizations": [
                            {
                                "id": "org-1",
                                "slug": "personal-u1",
                                "name": "Personal",
                                "is_personal": True,
                                "role": "owner",
                            }
                        ],
                    },
                ),
                httpx.Response(401, json={"error": "Unauthorized"}),
            ]
        )
        router.post(f"{api_url}/api/auth/cli-login").mock(
            side_effect=[
                httpx.Response(
                    200,
                    json={
                        "token": "lcmp_live_11112222333344445555666677778888",
                        "email": "dev@example.com",
                        "personal_org": "personal-u1",
                    },
                ),
                httpx.Response(401, json={"error": "Invalid email or password"}),
            ]
        )

        identity = await verify_token("lcmp_live_valid")
        assert identity.email == "dev@example.com"
        assert identity.organizations[0].slug == "personal-u1"

        with pytest.raises(AuthError, match="Invalid or revoked"):
            await verify_token("lcmp_live_bad")

        creds = await login_with_password("dev@example.com", "secret-pw")
        assert creds.token == "lcmp_live_11112222333344445555666677778888"
        assert creds.default_org == "personal-u1"

        with pytest.raises(AuthError, match="Invalid email or password"):
            await login_with_password("dev@example.com", "wrong-pw")


async def test_login_with_browser_loopback_flow() -> None:
    """login_with_browser validates CSRF state on 127.0.0.1 callback and verifies token."""
    api_url = "https://mock.llmcmp.test"
    captured_urls: list[str] = []
    callback_done = threading.Event()

    def _on_url(url: str) -> None:
        captured_urls.append(url)

        def _hit_callback() -> None:
            parsed = urllib.parse.urlparse(url)
            params = urllib.parse.parse_qs(parsed.query)
            cb_url = params["callback"][0]
            state = params["state"][0]

            # 1. Mismatched state must be rejected with HTTP 400
            bad_req = f"{cb_url}?state=wrong-state&token=lcmp_live_bad"
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(bad_req, timeout=5)
            assert exc_info.value.code == 400

            # 2. Valid state + token must succeed with HTTP 200
            good_req = (
                f"{cb_url}?state={urllib.parse.quote(state)}&token=lcmp_live_browser_token_123"
            )
            with urllib.request.urlopen(good_req, timeout=5) as resp:
                assert resp.status == 200
            callback_done.set()

        threading.Thread(target=_hit_callback, daemon=True).start()

    with respx.mock(assert_all_called=True) as router:
        router.get(f"{api_url}/api/auth/me").mock(
            return_value=httpx.Response(
                200,
                json={
                    "user_id": "u-browser",
                    "email": "browser@example.com",
                    "organizations": [
                        {
                            "id": "org-b",
                            "slug": "personal-ub",
                            "name": "Personal",
                            "is_personal": True,
                            "role": "owner",
                        }
                    ],
                },
            )
        )

        creds = await login_with_browser(
            api_url=api_url,
            timeout_s=10.0,
            open_browser=False,
            on_url=_on_url,
        )

    assert callback_done.is_set()
    assert len(captured_urls) == 1
    assert creds.token == "lcmp_live_browser_token_123"
    assert creds.email == "browser@example.com"
    assert creds.default_org == "personal-ub"


def test_sanitize_report_for_sync_and_resolve_settings() -> None:
    """sanitize_report_for_sync strips outputs unless include_outputs=True."""
    suite_report = _sample_suite_report()

    stripped = sanitize_report_for_sync(suite_report, include_outputs=False)
    run_entry = stripped["cases"][0]["runs"][0]
    assert run_entry["result"]["content"] == ""
    assert run_entry["result"]["tool_calls"] == []
    assert run_entry["result"]["timings"]["tokens_per_sec"] == 52.0
    assert run_entry["outcomes"][0]["passed"] is True
    assert stripped["pass_rate"] == 1.0

    full = sanitize_report_for_sync(suite_report, include_outputs=True)
    full_run = full["cases"][0]["runs"][0]
    assert full_run["result"]["content"] == "SECRET RAW MODEL OUTPUT"
    assert full_run["result"]["tool_calls"][0]["name"] == "lookup_secret"

    cmp_report = _sample_comparison_report()
    cmp_sanitized = sanitize_report_for_sync(cmp_report, include_outputs=False)
    assert cmp_sanitized["case_diffs"][0]["case_id"] == "case-1"

    suite_cfg = EvalSuite(
        suite="s",
        sync=SyncConfig(mode="online", org="acme", include_outputs=True),
        cases=[
            TestCase(
                id="c1",
                prompt="hi",
                assertions=[ContainsAssertion(values=["hi"])],
            )
        ],
    )
    resolved = resolve_sync_settings(
        suite_cfg,
        offline=True,
        org="other-org",
        include_outputs=False,
    )
    assert resolved.mode == "offline"
    assert resolved.org == "other-org"
    assert resolved.include_outputs is False

    with pytest.raises(ValueError, match="both --offline and --online"):
        resolve_sync_settings(suite_cfg, offline=True, online=True)


async def test_upload_run_success_and_error_handling() -> None:
    """upload_run sends sanitized payload and maps HTTP/network errors to SyncError."""
    api_url = "https://mock.llmcmp.test"
    creds = StoredCredentials(
        token="lcmp_live_token",
        email="dev@example.com",
        api_url=api_url,
    )
    sync_cfg = SyncConfig(mode="online", org="acme", project="core", include_outputs=False)
    report = _sample_suite_report()

    with respx.mock(assert_all_called=True) as router:
        router.post(f"{api_url}/api/runs").mock(
            side_effect=[
                httpx.Response(
                    201,
                    json={
                        "id": "run-123",
                        "org_slug": "acme",
                        "project_slug": "core",
                        "url": f"{api_url}/dashboard/acme/runs/run-123",
                    },
                ),
                httpx.Response(401, json={"error": "Unauthorized"}),
                httpx.Response(413, json={"error": "Payload too large"}),
                httpx.ConnectError("connection refused"),
            ]
        )

        result = await upload_run(report, sync_cfg, creds)
        assert result.id == "run-123"
        assert result.org_slug == "acme"
        assert result.url == f"{api_url}/dashboard/acme/runs/run-123"

        with pytest.raises(SyncError, match="401"):
            await upload_run(report, sync_cfg, creds)

        with pytest.raises(SyncError, match="413"):
            await upload_run(report, sync_cfg, creds)

        with pytest.raises(SyncError, match="Failed to upload run"):
            await upload_run(report, sync_cfg, creds)
