"""Unit tests for llmcmp.cli using CliRunner and respx."""

from __future__ import annotations

import io
import json
from pathlib import Path

import httpx
import pytest
import respx
from PIL import Image
from typer.testing import CliRunner

from llmcmp import __version__
from llmcmp.cli import app
from llmcmp.loader import load_suite, resolve_suite_schemas

runner = CliRunner()


def _ollama_ndjson(content: str) -> bytes:
    frames = [
        {"message": {"role": "assistant", "content": content}, "done": False},
        {
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 12,
            "eval_count": 20,
            "eval_duration": 400_000_000,
        },
    ]
    return "\n".join(json.dumps(f) for f in frames).encode("utf-8") + b"\n"


def test_cli_version() -> None:
    """--version prints `llmcmp <version>` and exits 0."""
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == f"llmcmp {__version__}"


def test_cli_init_scaffold_and_force_behavior(tmp_path: Path) -> None:
    """init scaffolds valid eval.yaml + schemas.py and protects existing files."""
    first = runner.invoke(app, ["init", str(tmp_path)])
    assert first.exit_code == 0
    assert (tmp_path / "eval.yaml").is_file()
    assert (tmp_path / "schemas.py").is_file()

    suite = load_suite(tmp_path / "eval.yaml")
    schemas = resolve_suite_schemas(suite, tmp_path / "eval.yaml")
    assert "schemas.py:Invoice" in schemas

    second = runner.invoke(app, ["init", str(tmp_path)])
    assert second.exit_code == 2

    forced = runner.invoke(app, ["init", str(tmp_path), "--force"])
    assert forced.exit_code == 0


def test_cli_run_pass_fail_error_and_exports(tmp_path: Path) -> None:
    """run exits 0 on pass, 1 on assertion fail, 2 on config/target error, and writes --out."""
    (tmp_path / "schemas.py").write_text(
        "from pydantic import BaseModel\nclass Invoice(BaseModel):\n    vendor: str\n",
        encoding="utf-8",
    )
    suite_path = tmp_path / "eval.yaml"
    suite_path.write_text(
        "suite: cli-run-test\n"
        "cases:\n"
        "  - id: inv-1\n"
        "    prompt: Extract\n"
        "    assertions:\n"
        "      - type: json_schema\n"
        "        schema: schemas.py:Invoice\n",
        encoding="utf-8",
    )

    md_out = tmp_path / "report.md"
    json_out = tmp_path / "report.json"
    html_out = tmp_path / "report.html"

    with respx.mock(assert_all_called=True) as router:
        router.post("http://127.0.0.1:11434/api/chat").mock(
            side_effect=[
                httpx.Response(200, content=_ollama_ndjson('{"vendor": "Acme"}')),
                httpx.Response(200, content=_ollama_ndjson('{"vendor": "Acme"}')),
                httpx.Response(200, content=_ollama_ndjson('{"vendor": "Acme"}')),
                httpx.Response(200, content=_ollama_ndjson("not json")),
            ]
        )

        res_md = runner.invoke(
            app,
            [
                "run",
                "ollama:qwen2.5:7b",
                "--suite",
                str(suite_path),
                "--no-warmup",
                "--no-preflight",
                "--out",
                str(md_out),
            ],
        )
        assert res_md.exit_code == 0
        assert "inv-1" in res_md.stdout
        assert md_out.is_file()
        assert "cli-run-test" in md_out.read_text(encoding="utf-8")

        res_json = runner.invoke(
            app,
            [
                "run",
                "ollama:qwen2.5:7b",
                "--suite",
                str(suite_path),
                "--no-warmup",
                "--no-preflight",
                "--out",
                str(json_out),
            ],
        )
        assert res_json.exit_code == 0
        assert json.loads(json_out.read_text(encoding="utf-8"))["suite"] == "cli-run-test"

        res_html = runner.invoke(
            app,
            [
                "run",
                "ollama:qwen2.5:7b",
                "--suite",
                str(suite_path),
                "--no-warmup",
                "--no-preflight",
                "--out",
                str(html_out),
            ],
        )
        assert res_html.exit_code == 0
        assert html_out.is_file()
        assert html_out.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")

        res_fail = runner.invoke(
            app,
            [
                "run",
                "ollama:qwen2.5:7b",
                "--suite",
                str(suite_path),
                "--no-warmup",
                "--no-preflight",
            ],
        )
        assert res_fail.exit_code == 1

    missing_suite = runner.invoke(
        app,
        ["run", "ollama:qwen2.5:7b", "--suite", str(tmp_path / "missing.yaml")],
    )
    assert missing_suite.exit_code == 2

    bad_target = runner.invoke(
        app,
        ["run", "invalid_target", "--suite", str(suite_path)],
    )
    assert bad_target.exit_code == 2


def test_cli_compare_regression_pass_and_strict(tmp_path: Path) -> None:
    """compare exits 1 on regression, 0 when no regression, and 1 with --strict on failure."""
    (tmp_path / "schemas.py").write_text(
        "from pydantic import BaseModel\nclass Invoice(BaseModel):\n    vendor: str\n",
        encoding="utf-8",
    )
    suite_path = tmp_path / "eval.yaml"
    suite_path.write_text(
        "suite: cli-compare-test\n"
        "cases:\n"
        "  - id: inv-1\n"
        "    prompt: Extract\n"
        "    assertions:\n"
        "      - type: json_schema\n"
        "        schema: schemas.py:Invoice\n",
        encoding="utf-8",
    )
    diff_out = tmp_path / "diff.md"
    diff_html_out = tmp_path / "diff.html"

    def _model_response(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        if model == "base-pass":
            return httpx.Response(200, content=_ollama_ndjson('{"vendor": "Acme"}'))
        return httpx.Response(200, content=_ollama_ndjson("broken json"))

    with respx.mock(assert_all_called=True) as router:
        router.post("http://127.0.0.1:11434/api/chat").mock(side_effect=_model_response)

        # Regression: base-pass passes, cand-fail fails -> exit 1 + diff.md written
        res_reg = runner.invoke(
            app,
            [
                "compare",
                "ollama:base-pass",
                "ollama:cand-fail",
                "--suite",
                str(suite_path),
                "--no-warmup",
                "--no-preflight",
                "--out",
                str(diff_out),
            ],
        )
        assert res_reg.exit_code == 1
        assert "▼ REGR" in res_reg.stdout
        assert diff_out.is_file()
        assert "`regression`" in diff_out.read_text(encoding="utf-8")

        # HTML comparison export
        res_html = runner.invoke(
            app,
            [
                "compare",
                "ollama:base-pass",
                "ollama:cand-fail",
                "--suite",
                str(suite_path),
                "--no-warmup",
                "--no-preflight",
                "--out",
                str(diff_html_out),
            ],
        )
        assert res_html.exit_code == 1
        assert diff_html_out.is_file()
        assert diff_html_out.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")

        # Unchanged fail: both fail -> 0 regressions -> exit 0 without --strict
        res_unchanged_fail = runner.invoke(
            app,
            [
                "compare",
                "ollama:base-fail",
                "ollama:cand-fail",
                "--suite",
                str(suite_path),
                "--no-warmup",
                "--no-preflight",
            ],
        )
        assert res_unchanged_fail.exit_code == 0

        # Same unchanged fail with --strict -> exit 1
        res_strict = runner.invoke(
            app,
            [
                "compare",
                "ollama:base-fail",
                "ollama:cand-fail",
                "--suite",
                str(suite_path),
                "--no-warmup",
                "--no-preflight",
                "--strict",
            ],
        )
        assert res_strict.exit_code == 1


def test_cli_repeatable_out_writes_all_formats(tmp_path: Path) -> None:
    """Passing -o multiple times writes Markdown, HTML, and JSON in a single invocation."""
    (tmp_path / "schemas.py").write_text(
        "from pydantic import BaseModel\nclass Invoice(BaseModel):\n    vendor: str\n",
        encoding="utf-8",
    )
    suite_path = tmp_path / "eval.yaml"
    suite_path.write_text(
        "suite: multi-out-test\n"
        "cases:\n"
        "  - id: inv-1\n"
        "    prompt: Extract\n"
        "    assertions:\n"
        "      - type: json_schema\n"
        "        schema: schemas.py:Invoice\n",
        encoding="utf-8",
    )

    run_md = tmp_path / "run.md"
    run_html = tmp_path / "run.html"
    run_svg = tmp_path / "run.svg"
    run_png = tmp_path / "run.png"
    run_json = tmp_path / "run.json"

    cmp_md = tmp_path / "cmp.md"
    cmp_html = tmp_path / "cmp.html"
    cmp_svg = tmp_path / "cmp.svg"
    cmp_png = tmp_path / "cmp.png"
    cmp_json = tmp_path / "cmp.json"

    with respx.mock(assert_all_called=True) as router:
        router.post("http://127.0.0.1:11434/api/chat").mock(
            return_value=httpx.Response(200, content=_ollama_ndjson('{"vendor": "Acme"}'))
        )

        res_run = runner.invoke(
            app,
            [
                "run",
                "ollama:qwen",
                "--suite",
                str(suite_path),
                "--no-warmup",
                "--no-preflight",
                "-o",
                str(run_md),
                "-o",
                str(run_html),
                "-o",
                str(run_svg),
                "-o",
                str(run_png),
                "-o",
                str(run_json),
            ],
        )
        assert res_run.exit_code == 0

        res_cmp = runner.invoke(
            app,
            [
                "compare",
                "ollama:q8",
                "ollama:q4",
                "--suite",
                str(suite_path),
                "--no-warmup",
                "--no-preflight",
                "-o",
                str(cmp_md),
                "-o",
                str(cmp_html),
                "-o",
                str(cmp_svg),
                "-o",
                str(cmp_png),
                "-o",
                str(cmp_json),
            ],
        )
        assert res_cmp.exit_code == 0

    for md_path, html_path, svg_path, png_path, json_path in (
        (run_md, run_html, run_svg, run_png, run_json),
        (cmp_md, cmp_html, cmp_svg, cmp_png, cmp_json),
    ):
        assert md_path.is_file() and "multi-out-test" in md_path.read_text(encoding="utf-8")
        assert html_path.is_file() and html_path.read_text(encoding="utf-8").startswith(
            "<!DOCTYPE html>"
        )
        assert svg_path.is_file() and svg_path.read_text(encoding="utf-8").startswith("<svg")
        png_bytes = png_path.read_bytes()
        assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        with Image.open(io.BytesIO(png_bytes)) as img:
            assert img.width == 1600
        assert (
            json_path.is_file()
            and json.loads(json_path.read_text(encoding="utf-8"))["suite"] == "multi-out-test"
        )


def test_cli_render_offline_suite_and_comparison(tmp_path: Path) -> None:
    """render loads saved JSON reports offline, prints tables, exports formats, and validates."""
    (tmp_path / "schemas.py").write_text(
        "from pydantic import BaseModel\nclass Invoice(BaseModel):\n    vendor: str\n",
        encoding="utf-8",
    )
    suite_path = tmp_path / "eval.yaml"
    suite_path.write_text(
        "suite: render-test\n"
        "cases:\n"
        "  - id: inv-1\n"
        "    prompt: Extract\n"
        "    assertions:\n"
        "      - type: json_schema\n"
        "        schema: schemas.py:Invoice\n",
        encoding="utf-8",
    )

    suite_json = tmp_path / "suite.json"
    cmp_json = tmp_path / "cmp.json"

    with respx.mock(assert_all_called=True) as router:
        router.post("http://127.0.0.1:11434/api/chat").mock(
            return_value=httpx.Response(200, content=_ollama_ndjson('{"vendor": "Acme"}'))
        )
        assert (
            runner.invoke(
                app,
                [
                    "run",
                    "ollama:qwen",
                    "--suite",
                    str(suite_path),
                    "--no-warmup",
                    "--no-preflight",
                    "-o",
                    str(suite_json),
                ],
            ).exit_code
            == 0
        )
        assert (
            runner.invoke(
                app,
                [
                    "compare",
                    "ollama:q8",
                    "ollama:q4",
                    "--suite",
                    str(suite_path),
                    "--no-warmup",
                    "--no-preflight",
                    "-o",
                    str(cmp_json),
                ],
            ).exit_code
            == 0
        )

    # Terminal render without -o (no network mocks needed)
    suite_term = runner.invoke(app, ["render", str(suite_json)])
    assert suite_term.exit_code == 0
    assert "render-test" in suite_term.stdout
    assert "inv-1" in suite_term.stdout

    cmp_term = runner.invoke(app, ["render", str(cmp_json)])
    assert cmp_term.exit_code == 0
    assert "render-test" in cmp_term.stdout
    assert "= PASS" in cmp_term.stdout

    # Multi-format offline export
    out_dir = tmp_path / "rendered"
    res_export = runner.invoke(
        app,
        [
            "render",
            str(cmp_json),
            "-o",
            str(out_dir / "card.png"),
            "-o",
            str(out_dir / "card.svg"),
            "-o",
            str(out_dir / "diff.html"),
            "-o",
            str(out_dir / "diff.md"),
        ],
    )
    assert res_export.exit_code == 0
    assert (out_dir / "card.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert (out_dir / "card.svg").read_text(encoding="utf-8").startswith("<svg")
    assert (out_dir / "diff.html").read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    assert "render-test" in (out_dir / "diff.md").read_text(encoding="utf-8")

    # Error handling: missing file, malformed JSON, non-object JSON, invalid schema
    assert runner.invoke(app, ["render", str(tmp_path / "missing.json")]).exit_code == 2

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    assert runner.invoke(app, ["render", str(bad_json)]).exit_code == 2

    array_json = tmp_path / "array.json"
    array_json.write_text("[]", encoding="utf-8")
    assert runner.invoke(app, ["render", str(array_json)]).exit_code == 2

    invalid_model = tmp_path / "invalid_model.json"
    invalid_model.write_text('{"foo": "bar"}', encoding="utf-8")
    assert runner.invoke(app, ["render", str(invalid_model)]).exit_code == 2


def test_cli_auth_login_status_logout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """auth login --token, status, whoami, and logout manage credentials cleanly."""
    api_url = "https://mock.llmcmp.test"
    monkeypatch.setenv("LLMCMP_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("LLMCMP_API_URL", api_url)
    monkeypatch.delenv("LLMCMP_API_KEY", raising=False)

    with respx.mock(assert_all_called=True) as router:
        router.get(f"{api_url}/api/auth/me").mock(
            return_value=httpx.Response(
                200,
                json={
                    "user_id": "u-1",
                    "email": "cli@example.com",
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
            )
        )

        res_login = runner.invoke(
            app,
            ["auth", "login", "--token", "lcmp_live_cli_token_123"],
        )
        assert res_login.exit_code == 0
        assert "cli@example.com" in res_login.stdout
        assert (tmp_path / "cfg" / "credentials.json").is_file()

        res_status = runner.invoke(app, ["auth", "status"])
        assert res_status.exit_code == 0
        assert "personal-u1" in res_status.stdout

        res_whoami = runner.invoke(app, ["auth", "whoami"])
        assert res_whoami.exit_code == 0
        assert "cli@example.com" in res_whoami.stdout

    res_logout = runner.invoke(app, ["auth", "logout"])
    assert res_logout.exit_code == 0
    assert not (tmp_path / "cfg" / "credentials.json").exists()

    res_missing = runner.invoke(app, ["auth", "status"])
    assert res_missing.exit_code == 1


def test_cli_init_sync_modes(tmp_path: Path) -> None:
    """init --offline and --online write valid sync config blocks into eval.yaml."""
    offline_dir = tmp_path / "offline"
    res_off = runner.invoke(app, ["init", str(offline_dir), "--offline"])
    assert res_off.exit_code == 0
    off_suite = load_suite(offline_dir / "eval.yaml")
    assert off_suite.sync is not None
    assert off_suite.sync.mode == "offline"
    assert off_suite.sync.include_outputs is False

    online_dir = tmp_path / "online"
    res_on = runner.invoke(
        app,
        ["init", str(online_dir), "--online", "--org", "acme-ai"],
    )
    assert res_on.exit_code == 0
    on_suite = load_suite(online_dir / "eval.yaml")
    assert on_suite.sync is not None
    assert on_suite.sync.mode == "online"
    assert on_suite.sync.org == "acme-ai"


def test_cli_run_online_and_offline_sync_behavior(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run --online uploads sanitized payload; sync error warns without failing passing tests."""
    api_url = "https://mock.llmcmp.test"
    monkeypatch.setenv("LLMCMP_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("LLMCMP_API_URL", api_url)
    monkeypatch.setenv("LLMCMP_API_KEY", "lcmp_live_ci_token")

    (tmp_path / "schemas.py").write_text(
        "from pydantic import BaseModel\nclass Invoice(BaseModel):\n    vendor: str\n",
        encoding="utf-8",
    )
    suite_path = tmp_path / "eval.yaml"
    suite_path.write_text(
        "suite: cli-sync-test\n"
        "cases:\n"
        "  - id: inv-1\n"
        "    prompt: Extract\n"
        "    assertions:\n"
        "      - type: json_schema\n"
        "        schema: schemas.py:Invoice\n",
        encoding="utf-8",
    )

    uploaded_bodies: list[dict[str, object]] = []

    def _capture_upload(request: httpx.Request) -> httpx.Response:
        uploaded_bodies.append(json.loads(request.content))
        return httpx.Response(
            201,
            json={
                "id": "run-99",
                "org_slug": "personal-u1",
                "project_slug": "cli-sync-test",
                "url": f"{api_url}/dashboard/personal-u1/runs/run-99",
            },
        )

    with respx.mock(assert_all_called=True) as router:
        router.post("http://127.0.0.1:11434/api/chat").mock(
            return_value=httpx.Response(200, content=_ollama_ndjson('{"vendor": "Acme"}'))
        )
        router.post(f"{api_url}/api/runs").mock(side_effect=_capture_upload)

        res_online = runner.invoke(
            app,
            [
                "run",
                "ollama:qwen2.5:7b",
                "--suite",
                str(suite_path),
                "--no-warmup",
                "--no-preflight",
                "--online",
            ],
        )
        assert res_online.exit_code == 0
        assert f"{api_url}/dashboard/personal-u1/runs/run-99" in res_online.output
        assert len(uploaded_bodies) == 1
        report_payload = uploaded_bodies[0]["report"]
        assert isinstance(report_payload, dict)
        assert report_payload["cases"][0]["runs"][0]["result"]["content"] == ""

    # Offline run must make zero /api/runs requests
    with respx.mock(assert_all_called=True) as router:
        router.post("http://127.0.0.1:11434/api/chat").mock(
            return_value=httpx.Response(200, content=_ollama_ndjson('{"vendor": "Acme"}'))
        )
        res_offline = runner.invoke(
            app,
            [
                "run",
                "ollama:qwen2.5:7b",
                "--suite",
                str(suite_path),
                "--no-warmup",
                "--no-preflight",
                "--offline",
            ],
        )
        assert res_offline.exit_code == 0
        assert "https://llmcmp.shivamramraika.com/" in res_offline.output

    # Sync network error must warn gracefully without flipping exit code 0 -> non-zero
    with respx.mock(assert_all_called=True) as router:
        router.post("http://127.0.0.1:11434/api/chat").mock(
            return_value=httpx.Response(200, content=_ollama_ndjson('{"vendor": "Acme"}'))
        )
        router.post(f"{api_url}/api/runs").mock(side_effect=httpx.ConnectError("offline"))
        res_sync_err = runner.invoke(
            app,
            [
                "run",
                "ollama:qwen2.5:7b",
                "--suite",
                str(suite_path),
                "--no-warmup",
                "--no-preflight",
                "--online",
            ],
        )
        assert res_sync_err.exit_code == 0
        assert "Sync failed" in res_sync_err.output


def test_cli_validate_and_json_output(tmp_path: Path) -> None:
    """validate exits 0 on valid suite, 2 on invalid suite, and supports --json."""
    (tmp_path / "schemas.py").write_text(
        "from pydantic import BaseModel\nclass Invoice(BaseModel):\n    vendor: str\n",
        encoding="utf-8",
    )
    valid_suite = tmp_path / "eval.yaml"
    valid_suite.write_text(
        "suite: cli-validate-test\n"
        "cases:\n"
        "  - id: inv-1\n"
        "    prompt: Extract\n"
        "    assertions:\n"
        "      - type: json_schema\n"
        "        schema: schemas.py:Invoice\n",
        encoding="utf-8",
    )

    res_ok = runner.invoke(app, ["validate", str(valid_suite)])
    assert res_ok.exit_code == 0
    assert "VALID" in res_ok.stdout
    assert "cli-validate-test" in res_ok.stdout

    res_json = runner.invoke(app, ["validate", str(valid_suite), "--json"])
    assert res_json.exit_code == 0
    payload = json.loads(res_json.stdout)
    assert payload["valid"] is True
    assert payload["case_count"] == 1
    assert payload["resolved_schemas"] == ["schemas.py:Invoice"]

    bad_suite = tmp_path / "bad.yaml"
    bad_suite.write_text(
        "suite: bad-regex\n"
        "cases:\n"
        "  - id: r1\n"
        "    prompt: Hi\n"
        "    assertions:\n"
        "      - type: regex\n"
        "        pattern: '[unclosed'\n",
        encoding="utf-8",
    )
    res_bad = runner.invoke(app, ["validate", str(bad_suite)])
    assert res_bad.exit_code == 2
    assert "INVALID" in res_bad.stdout


def test_cli_doctor_local_and_cloud_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """doctor renders local status / JSON cleanly and exits 1 if --cloud fails."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.delenv("LLAMACPP_HOST", raising=False)
    monkeypatch.delenv("LLAMACPP_URL", raising=False)
    monkeypatch.delenv("LLMCMP_API_KEY", raising=False)
    monkeypatch.setenv("LLMCMP_CONFIG_DIR", str(tmp_path / "cfg"))

    with respx.mock(assert_all_called=True) as router:
        router.get("http://127.0.0.1:11434/api/tags").mock(
            return_value=httpx.Response(200, json={"models": [{"name": "llama3.2:3b"}]})
        )
        router.get("http://127.0.0.1:8080/health").mock(side_effect=httpx.ConnectError("refused"))
        router.get("http://127.0.0.1:1234/v1/models").mock(
            side_effect=httpx.ConnectError("refused")
        )
        router.get("http://127.0.0.1:8000/v1/models").mock(
            side_effect=httpx.ConnectError("refused")
        )

        res_doc = runner.invoke(app, ["doctor"])
        assert res_doc.exit_code == 0
        assert "Ollama" in res_doc.stdout
        assert "llama3.2:3b" in res_doc.stdout

    with respx.mock(assert_all_called=True) as router:
        router.get("http://127.0.0.1:11434/api/tags").mock(
            side_effect=httpx.ConnectError("refused")
        )
        router.get("http://127.0.0.1:8080/health").mock(side_effect=httpx.ConnectError("refused"))
        router.get("http://127.0.0.1:1234/v1/models").mock(
            side_effect=httpx.ConnectError("refused")
        )
        router.get("http://127.0.0.1:8000/v1/models").mock(
            side_effect=httpx.ConnectError("refused")
        )

        res_json = runner.invoke(app, ["doctor", "--json"])
        assert res_json.exit_code == 0
        doc_payload = json.loads(res_json.stdout)
        assert doc_payload["cloud"] is None
        assert len(doc_payload["endpoints"]) == 4

    with respx.mock(assert_all_called=True) as router:
        router.get("http://127.0.0.1:11434/api/tags").mock(
            side_effect=httpx.ConnectError("refused")
        )
        router.get("http://127.0.0.1:8080/health").mock(side_effect=httpx.ConnectError("refused"))
        router.get("http://127.0.0.1:1234/v1/models").mock(
            side_effect=httpx.ConnectError("refused")
        )
        router.get("http://127.0.0.1:8000/v1/models").mock(
            side_effect=httpx.ConnectError("refused")
        )

        res_cloud_fail = runner.invoke(app, ["doctor", "--cloud"])
        assert res_cloud_fail.exit_code == 1


def test_cli_init_templates_and_list(tmp_path: Path) -> None:
    """init --list-templates lists all templates and --template scaffolds valid suites."""
    res_list = runner.invoke(app, ["init", "--list-templates"])
    assert res_list.exit_code == 0
    for name in (
        "default",
        "json-extraction",
        "tool-calling",
        "rag-groundedness",
        "code-generation",
        "ci-gate",
    ):
        assert name in res_list.stdout

    json_dir = tmp_path / "json-proj"
    res_json = runner.invoke(
        app,
        ["init", str(json_dir), "--template", "json-extraction", "--offline"],
    )
    assert res_json.exit_code == 0
    assert (json_dir / "eval.yaml").is_file()
    assert (json_dir / "schemas.py").is_file()
    assert runner.invoke(app, ["validate", str(json_dir / "eval.yaml")]).exit_code == 0

    ci_dir = tmp_path / "ci-proj"
    res_ci = runner.invoke(
        app,
        ["init", str(ci_dir), "--template", "ci-gate", "--offline"],
    )
    assert res_ci.exit_code == 0
    assert (ci_dir / ".github" / "workflows" / "llmcmp.yml").is_file()
    assert runner.invoke(app, ["validate", str(ci_dir / "eval.yaml")]).exit_code == 0

    res_bad = runner.invoke(app, ["init", str(tmp_path / "bad"), "--template", "nope"])
    assert res_bad.exit_code == 2


def test_cli_run_and_compare_case_filter(tmp_path: Path) -> None:
    """run -k and compare -k execute only matching cases and exit 2 on zero matches."""
    suite_path = tmp_path / "eval.yaml"
    suite_path.write_text(
        "suite: filter-cli-test\n"
        "cases:\n"
        "  - id: alpha-01\n"
        "    prompt: Say alpha\n"
        "    assertions:\n"
        "      - type: contains\n"
        "        values: ['alpha']\n"
        "  - id: beta-02\n"
        "    prompt: Say beta\n"
        "    assertions:\n"
        "      - type: contains\n"
        "        values: ['beta']\n",
        encoding="utf-8",
    )

    with respx.mock(assert_all_called=True) as router:
        router.post("http://127.0.0.1:11434/api/chat").mock(
            side_effect=[
                httpx.Response(200, content=_ollama_ndjson("alpha")),
                httpx.Response(200, content=_ollama_ndjson("beta")),
                httpx.Response(200, content=_ollama_ndjson("beta")),
            ]
        )

        res_run = runner.invoke(
            app,
            [
                "run",
                "ollama:qwen",
                "--suite",
                str(suite_path),
                "-k",
                "alpha",
                "--no-warmup",
                "--no-preflight",
            ],
        )
        assert res_run.exit_code == 0
        assert "alpha-01" in res_run.stdout
        assert "beta-02" not in res_run.stdout

        res_cmp = runner.invoke(
            app,
            [
                "compare",
                "ollama:q8",
                "ollama:q4",
                "--suite",
                str(suite_path),
                "-k",
                "beta",
                "--no-warmup",
                "--no-preflight",
            ],
        )
        assert res_cmp.exit_code == 0
        assert "beta-02" in res_cmp.stdout
        assert "alpha-01" not in res_cmp.stdout

    res_none = runner.invoke(
        app,
        ["run", "ollama:qwen", "--suite", str(suite_path), "-k", "missing-id"],
    )
    assert res_none.exit_code == 2
