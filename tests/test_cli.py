"""Unit tests for llmcmp.cli using CliRunner and respx."""

from __future__ import annotations

import io
import json
from pathlib import Path

import httpx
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
