"""Tests for static suite validation, case filtering, and local doctor diagnostics."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import respx

from llmcmp.doctor import run_doctor
from llmcmp.loader import filter_suite_cases, load_suite
from llmcmp.models import BackendKind
from llmcmp.templates import list_templates, render_template_files
from llmcmp.validator import validate_suite_file

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"


def test_validate_suite_file_valid_and_all_examples(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """validate_suite_file passes on valid suites and every bundled example suite."""
    monkeypatch.delenv("LLMCMP_API_KEY", raising=False)
    monkeypatch.setenv("LLMCMP_CONFIG_DIR", str(tmp_path / "cfg"))

    example_evals = sorted(EXAMPLES_DIR.glob("*/eval*.yaml"))
    assert len(example_evals) >= 6

    for eval_file in example_evals:
        report = validate_suite_file(eval_file)
        assert report.valid is True, f"{eval_file} failed validation: {report.errors}"
        assert len(report.errors) == 0
        assert report.case_count >= 1


def test_all_builtin_templates_render_and_validate(tmp_path: Path) -> None:
    """Every built-in starter template renders cleanly and passes validate_suite_file."""
    templates = list_templates()
    assert len(templates) == 6
    for tmpl in templates:
        rendered = render_template_files(tmpl.name, sync_mode="offline")
        target_dir = tmp_path / tmpl.name
        for rel_path, content in rendered.items():
            out_file = target_dir / rel_path
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(content, encoding="utf-8")
        report = validate_suite_file(target_dir / "eval.yaml")
        assert report.valid is True, f"Template '{tmpl.name}' failed: {report.errors}"
        assert len(report.errors) == 0


def test_validate_suite_file_error_cases(tmp_path: Path) -> None:
    """validate_suite_file reports clear errors for missing, broken, duplicate, regex, schema."""
    missing = validate_suite_file(tmp_path / "missing.yaml")
    assert missing.valid is False
    assert missing.errors[0].code == "file_not_found"

    bad_yaml = tmp_path / "broken.yaml"
    bad_yaml.write_text("suite: broken\ncases: [unclosed\n", encoding="utf-8")
    broken_res = validate_suite_file(bad_yaml)
    assert broken_res.valid is False
    assert broken_res.errors[0].code == "yaml_syntax"

    dup_yaml = tmp_path / "dup.yaml"
    dup_yaml.write_text(
        "suite: dup-test\n"
        "cases:\n"
        "  - id: c1\n"
        "    prompt: Hi\n"
        "    assertions:\n"
        "      - type: contains\n"
        "        values: ['hi']\n"
        "  - id: c1\n"
        "    prompt: Hello\n"
        "    assertions:\n"
        "      - type: contains\n"
        "        values: ['hello']\n",
        encoding="utf-8",
    )
    dup_res = validate_suite_file(dup_yaml)
    assert dup_res.valid is False
    assert any(err.code == "duplicate_case_id" and err.case_id == "c1" for err in dup_res.errors)

    bad_regex_yaml = tmp_path / "bad_regex.yaml"
    bad_regex_yaml.write_text(
        "suite: regex-test\n"
        "cases:\n"
        "  - id: r1\n"
        "    prompt: Hi\n"
        "    assertions:\n"
        "      - type: regex\n"
        "        pattern: '[unclosed'\n",
        encoding="utf-8",
    )
    regex_res = validate_suite_file(bad_regex_yaml)
    assert regex_res.valid is False
    assert any(err.code == "invalid_regex" and err.case_id == "r1" for err in regex_res.errors)

    (tmp_path / "not_a_model.py").write_text("class NotAModel:\n    pass\n", encoding="utf-8")
    bad_schema_yaml = tmp_path / "bad_schema.yaml"
    bad_schema_yaml.write_text(
        "suite: schema-test\n"
        "cases:\n"
        "  - id: s1\n"
        "    prompt: Hi\n"
        "    assertions:\n"
        "      - type: json_schema\n"
        "        schema: not_a_model.py:NotAModel\n"
        "  - id: s2\n"
        "    prompt: Hi\n"
        "    assertions:\n"
        "      - type: json_schema\n"
        "        schema: missing.py:Invoice\n",
        encoding="utf-8",
    )
    schema_res = validate_suite_file(bad_schema_yaml)
    assert schema_res.valid is False
    assert len(schema_res.errors) == 2
    assert all(err.code == "schema_resolution" for err in schema_res.errors)


def test_validate_suite_file_non_fatal_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """validate_suite_file warns on online without creds and llm_judge without judge target."""
    monkeypatch.delenv("LLMCMP_API_KEY", raising=False)
    monkeypatch.setenv("LLMCMP_CONFIG_DIR", str(tmp_path / "cfg"))

    warn_yaml = tmp_path / "warn.yaml"
    warn_yaml.write_text(
        "suite: warn-test\n"
        "sync:\n"
        "  mode: online\n"
        "cases:\n"
        "  - id: j1\n"
        "    prompt: Explain\n"
        "    assertions:\n"
        "      - type: llm_judge\n"
        "        rubric: Clear explanation\n",
        encoding="utf-8",
    )
    report = validate_suite_file(warn_yaml)
    assert report.valid is True
    assert len(report.errors) == 0
    warning_codes = {w.code for w in report.warnings}
    assert warning_codes == {"missing_credentials", "missing_judge_target"}


def test_filter_suite_cases(tmp_path: Path) -> None:
    """filter_suite_cases handles single, comma, case-insensitive, tags, and zero-match."""
    suite_path = tmp_path / "eval.yaml"
    suite_path.write_text(
        "suite: filter-test\n"
        "cases:\n"
        "  - id: json-01\n"
        "    prompt: A\n"
        "    assertions:\n"
        "      - type: contains\n"
        "        values: ['a']\n"
        "  - id: tool-02\n"
        "    prompt: B\n"
        "    assertions:\n"
        "      - type: contains\n"
        "        values: ['b']\n"
        "  - id: rule-03\n"
        "    prompt: C\n"
        "    assertions:\n"
        "      - type: contains\n"
        "        values: ['c']\n",
        encoding="utf-8",
    )
    suite = load_suite(suite_path)

    assert [c.id for c in filter_suite_cases(suite, []).cases] == ["json-01", "tool-02", "rule-03"]
    assert [c.id for c in filter_suite_cases(suite, ["TOOL"]).cases] == ["tool-02"]
    assert [c.id for c in filter_suite_cases(suite, ["rule,json"]).cases] == ["json-01", "rule-03"]
    assert [c.id for c in filter_suite_cases(suite, ["tool-02", "json-01"]).cases] == [
        "json-01",
        "tool-02",
    ]

    # Optional tags attribute support
    tagged_cases = [
        SimpleNamespace(id="alpha", tags=["smoke", "fast"]),
        SimpleNamespace(id="beta", tags=["slow"]),
    ]
    fake_suite = SimpleNamespace(
        cases=tagged_cases,
        model_copy=lambda update: SimpleNamespace(cases=update["cases"]),
    )
    filtered_tags = filter_suite_cases(fake_suite, ["SMOKE"])  # type: ignore[arg-type]
    assert [c.id for c in filtered_tags.cases] == ["alpha"]

    with pytest.raises(ValueError, match="Available case IDs: json-01, tool-02, rule-03"):
        filter_suite_cases(suite, ["nonexistent"])


@pytest.mark.asyncio
async def test_run_doctor_local_only_and_cloud(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_doctor probes local endpoints concurrently, skips cloud by default, and checks auth."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.delenv("LLAMACPP_HOST", raising=False)
    monkeypatch.delenv("LLAMACPP_URL", raising=False)
    monkeypatch.delenv("LLMCMP_API_KEY", raising=False)

    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    creds_file = cfg_dir / "credentials.json"
    creds_file.write_text(
        '{"token": "lcmp_live_test_123", "api_url": "https://mock.llmcmp.test"}',
        encoding="utf-8",
    )
    if os.name == "posix":
        os.chmod(creds_file, 0o600)
    monkeypatch.setenv("LLMCMP_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setenv("LLMCMP_API_URL", "https://mock.llmcmp.test")

    suite_file = tmp_path / "eval.yaml"
    suite_file.write_text(
        "suite: doctor-suite\n"
        "cases:\n"
        "  - id: c1\n"
        "    prompt: Hi\n"
        "    assertions:\n"
        "      - type: contains\n"
        "        values: ['hi']\n",
        encoding="utf-8",
    )

    ollama_models = [{"name": f"model-{i}"} for i in range(6)]
    with respx.mock(assert_all_called=True) as router:
        router.get("http://127.0.0.1:11434/api/tags").mock(
            return_value=httpx.Response(200, json={"models": ollama_models})
        )
        router.get("http://127.0.0.1:8080/health").mock(
            return_value=httpx.Response(200, json={"status": "ok"})
        )
        router.get("http://127.0.0.1:8080/v1/models").mock(
            return_value=httpx.Response(200, json={"data": [{"id": "qwen-q8.gguf"}]})
        )
        router.get("http://127.0.0.1:1234/v1/models").mock(
            side_effect=httpx.ConnectError("refused")
        )
        router.get("http://127.0.0.1:8000/v1/models").mock(
            side_effect=httpx.ConnectError("refused")
        )

        report = await run_doctor(cloud=False)

    assert report.cloud is None
    assert report.credentials_exists is True
    if os.name == "posix":
        assert report.credentials_permissions_ok is True
        assert report.credentials_mode == "0o600"
    assert report.suite_validation is not None
    assert report.suite_validation.valid is True
    assert report.next_step is not None and "lcmp run ollama:model-0" in report.next_step

    by_backend = {ep.name: ep for ep in report.endpoints}
    assert by_backend["Ollama"].reachable is True
    assert by_backend["Ollama"].model_count == 6
    assert len(by_backend["Ollama"].models) == 5
    assert by_backend["llama.cpp (llama-server)"].reachable is True
    assert by_backend["llama.cpp (llama-server)"].models == ["qwen-q8.gguf"]
    assert by_backend["LM Studio"].reachable is False
    assert by_backend["vLLM"].reachable is False
    assert by_backend["Ollama"].backend == BackendKind.OLLAMA

    # Cloud=True verifies /api/auth/me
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
        router.get("https://mock.llmcmp.test/api/auth/me").mock(
            return_value=httpx.Response(
                200,
                json={
                    "user_id": "u-1",
                    "email": "doc@example.com",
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

        cloud_report = await run_doctor(cloud=True)

    assert cloud_report.cloud is not None
    assert cloud_report.cloud.ok is True
    assert cloud_report.cloud.email == "doc@example.com"
    assert cloud_report.cloud.org_count == 1
