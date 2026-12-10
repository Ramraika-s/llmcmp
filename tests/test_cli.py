"""Unit tests for quantdiff.cli using CliRunner and respx."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import respx
from typer.testing import CliRunner

from quantdiff import __version__
from quantdiff.cli import app
from quantdiff.loader import load_suite, resolve_suite_schemas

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
    """--version prints `quantdiff <version>` and exits 0."""
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == f"quantdiff {__version__}"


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
                "--out",
                str(html_out),
            ],
        )
        assert res_html.exit_code == 0
        assert html_out.is_file()
        assert html_out.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")

        res_fail = runner.invoke(
            app,
            ["run", "ollama:qwen2.5:7b", "--suite", str(suite_path), "--no-warmup"],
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
                "--out",
                str(diff_out),
            ],
        )
        assert res_reg.exit_code == 1
        assert "REGRESSION" in res_reg.stdout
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
                "--strict",
            ],
        )
        assert res_strict.exit_code == 1
