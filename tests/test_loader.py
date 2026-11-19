"""Unit tests for quantdiff.loader."""

from __future__ import annotations

from pathlib import Path

import pytest

from quantdiff.loader import (
    ConfigLoadError,
    SchemaResolutionError,
    TargetResolutionError,
    load_suite,
    resolve_judge_target,
    resolve_schema,
    resolve_suite_schemas,
    resolve_target,
)
from quantdiff.models import BackendKind, EvalSuite, ModelTarget


def _write_minimal_suite(path: Path, extra_body: str = "") -> Path:
    content = (
        "suite: loader-test\n"
        "targets:\n"
        "  local:\n"
        "    backend: llamacpp\n"
        "    model: qwen-4b\n"
        "    base_url: http://127.0.0.1:8080/\n"
        "  aliased:\n"
        "    backend: ollama\n"
        "    model: llama3.2:3b\n"
        "    base_url: http://127.0.0.1:11434\n"
        "    alias: my-ollama\n"
        f"{extra_body}"
        "cases:\n"
        "  - id: c1\n"
        "    prompt: Say hello\n"
        "    assertions:\n"
        "      - type: contains\n"
        "        values: [hello]\n"
    )
    path.write_text(content, encoding="utf-8")
    return path


def test_load_suite_valid_file(tmp_path: Path) -> None:
    """Load a valid eval.yaml from tmp_path."""
    suite_file = _write_minimal_suite(tmp_path / "eval.yaml")
    suite = load_suite(suite_file)

    assert suite.suite == "loader-test"
    assert len(suite.cases) == 1
    assert suite.cases[0].id == "c1"
    assert "local" in suite.targets


def test_load_suite_missing_file(tmp_path: Path) -> None:
    """Missing file raises ConfigLoadError."""
    with pytest.raises(ConfigLoadError, match="Failed to read suite file"):
        load_suite(tmp_path / "does_not_exist.yaml")


def test_load_suite_malformed_yaml_includes_location(tmp_path: Path) -> None:
    """Malformed YAML syntax raises ConfigLoadError with line/column info."""
    bad_file = tmp_path / "bad.yaml"
    bad_file.write_text("suite: broken\ncases: [unclosed\n", encoding="utf-8")

    with pytest.raises(ConfigLoadError, match="line "):
        load_suite(bad_file)


def test_load_suite_empty_and_non_mapping_roots(tmp_path: Path) -> None:
    """Empty file and non-mapping root raise ConfigLoadError."""
    empty_file = tmp_path / "empty.yaml"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(ConfigLoadError, match="empty"):
        load_suite(empty_file)

    list_file = tmp_path / "list.yaml"
    list_file.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ConfigLoadError, match="YAML mapping"):
        load_suite(list_file)


def test_load_suite_validation_error_formats_field_path(tmp_path: Path) -> None:
    """Pydantic validation failures format `<field.path>: <message>` inside ConfigLoadError."""
    invalid_file = tmp_path / "invalid.yaml"
    invalid_file.write_text(
        "suite: bad-schema\n"
        "unknown_field: true\n"
        "cases:\n"
        "  - id: c1\n"
        "    prompt: hi\n"
        "    assertions:\n"
        "      - type: contains\n"
        "        values: [hi]\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigLoadError, match="unknown_field: Extra inputs are not permitted"):
        load_suite(invalid_file)


def test_resolve_target_named_yaml_lookup(tmp_path: Path) -> None:
    """Named YAML target lookup preserves explicit alias or auto-fills target key."""
    suite = load_suite(_write_minimal_suite(tmp_path / "eval.yaml"))

    local = resolve_target("local", suite=suite)
    assert local.alias == "local"
    assert local.base_url == "http://127.0.0.1:8080"
    assert local.display_name == "local"

    aliased = resolve_target("aliased", suite=suite)
    assert aliased.alias == "my-ollama"
    assert aliased.display_name == "my-ollama"


def test_resolve_target_shorthand_and_digests() -> None:
    """Resolve multi-colon Ollama tags, @sha256 digests, and @url overrides."""
    ollama_tag = resolve_target("ollama:llama3.2:3b-q4", env={})
    assert ollama_tag.backend == BackendKind.OLLAMA
    assert ollama_tag.model == "llama3.2:3b-q4"
    assert ollama_tag.base_url == "http://127.0.0.1:11434"

    ollama_digest = resolve_target("ollama:llama3.2@sha256:deadbeef", env={})
    assert ollama_digest.backend == BackendKind.OLLAMA
    assert ollama_digest.model == "llama3.2@sha256:deadbeef"
    assert ollama_digest.base_url == "http://127.0.0.1:11434"

    llamacpp = resolve_target("llamacpp:qwen-4b@http://127.0.0.1:8080/", env={})
    assert llamacpp.backend == BackendKind.LLAMACPP
    assert llamacpp.model == "qwen-4b"
    assert llamacpp.base_url == "http://127.0.0.1:8080"

    openai = resolve_target(
        "openai:local-model@https://example.local/v1/",
        env={"OPENAI_API_KEY": "sk-test-123"},
    )
    assert openai.backend == BackendKind.OPENAI_COMPAT
    assert openai.model == "local-model"
    assert openai.base_url == "https://example.local/v1"
    assert openai.api_key == "sk-test-123"


def test_resolve_target_env_defaults() -> None:
    """Environment variables override default base URLs for each backend."""
    ollama_no_scheme = resolve_target("ollama:qwen2.5", env={"OLLAMA_HOST": "10.0.0.5:11434/"})
    assert ollama_no_scheme.base_url == "http://10.0.0.5:11434"

    ollama_https = resolve_target("ollama:qwen2.5", env={"OLLAMA_HOST": "https://ollama.internal/"})
    assert ollama_https.base_url == "https://ollama.internal"

    llamacpp = resolve_target("llamacpp:qwen", env={"LLAMACPP_URL": "http://10.0.0.6:8081/"})
    assert llamacpp.base_url == "http://10.0.0.6:8081"

    openai = resolve_target(
        "openai:gpt-local",
        env={"OPENAI_BASE_URL": "http://10.0.0.7:1234/v1/", "OPENAI_API_KEY": ""},
    )
    assert openai.base_url == "http://10.0.0.7:1234/v1"
    assert openai.api_key is None


@pytest.mark.parametrize(
    "bad_spec",
    [
        "",
        "   ",
        "no_colon_here",
        "unknown_backend:model",
        "ollama:",
        "llamacpp:@http://127.0.0.1:8080",
        "openai:my-model@http://",
    ],
)
def test_resolve_target_invalid_specs(bad_spec: str) -> None:
    """Invalid target specs raise TargetResolutionError."""
    with pytest.raises(TargetResolutionError):
        resolve_target(bad_spec, env={})


def test_resolve_judge_target(tmp_path: Path) -> None:
    """Verify CLI override, named target, inline ModelTarget, shorthand, and None."""
    base_suite = load_suite(_write_minimal_suite(tmp_path / "eval.yaml"))
    assert resolve_judge_target(base_suite, env={}) is None

    suite_named_judge = EvalSuite.model_validate(
        {
            "suite": "judge-named",
            "targets": base_suite.targets,
            "judge": {"target": "local"},
            "cases": base_suite.cases,
        }
    )
    resolved_named = resolve_judge_target(suite_named_judge, env={})
    assert resolved_named is not None
    assert resolved_named.alias == "local"
    assert resolved_named.base_url == "http://127.0.0.1:8080"

    override = resolve_judge_target(suite_named_judge, cli_override="ollama:qwen2.5:14b", env={})
    assert override is not None
    assert override.backend == BackendKind.OLLAMA
    assert override.model == "qwen2.5:14b"

    inline_target = ModelTarget(
        backend=BackendKind.OPENAI_COMPAT,
        model="judge-model",
        base_url="http://127.0.0.1:9000/v1/",
    )
    suite_inline_judge = EvalSuite.model_validate(
        {
            "suite": "judge-inline",
            "judge": {"target": inline_target},
            "cases": base_suite.cases,
        }
    )
    resolved_inline = resolve_judge_target(suite_inline_judge, env={})
    assert resolved_inline is not None
    assert resolved_inline.base_url == "http://127.0.0.1:9000/v1"


def test_resolve_schema_file_with_future_annotations_and_nested_models(tmp_path: Path) -> None:
    """File-based schema with `from __future__ import annotations` and nested models works."""
    schema_file = tmp_path / "schemas.py"
    schema_file.write_text(
        "from __future__ import annotations\n"
        "from pydantic import BaseModel\n\n"
        "class LineItem(BaseModel):\n"
        "    sku: str\n"
        "    qty: int\n\n"
        "class Invoice(BaseModel):\n"
        "    invoice_id: str\n"
        "    items: list[LineItem]\n",
        encoding="utf-8",
    )

    invoice_cls = resolve_schema("schemas.py:Invoice", base_dir=tmp_path)
    instance = invoice_cls.model_validate(
        {"invoice_id": "INV-1", "items": [{"sku": "A1", "qty": 2}]}
    )
    assert instance.model_dump() == {"invoice_id": "INV-1", "items": [{"sku": "A1", "qty": 2}]}


def test_resolve_schema_avoids_collision_across_directories(tmp_path: Path) -> None:
    """Two different directories with schemas.py resolve independently without colliding."""
    dir_a = tmp_path / "suite_a"
    dir_b = tmp_path / "suite_b"
    dir_a.mkdir()
    dir_b.mkdir()

    (dir_a / "schemas.py").write_text(
        "from pydantic import BaseModel\nclass Invoice(BaseModel):\n    alpha: str\n",
        encoding="utf-8",
    )
    (dir_b / "schemas.py").write_text(
        "from pydantic import BaseModel\nclass Invoice(BaseModel):\n    beta: int\n",
        encoding="utf-8",
    )

    cls_a = resolve_schema("schemas.py:Invoice", base_dir=dir_a)
    cls_b = resolve_schema("schemas.py:Invoice", base_dir=dir_b)

    assert "alpha" in cls_a.model_fields
    assert "beta" not in cls_a.model_fields
    assert "beta" in cls_b.model_fields
    assert "alpha" not in cls_b.model_fields


def test_resolve_schema_dotted_module_and_errors(tmp_path: Path) -> None:
    """Dotted module import works and invalid schema references raise SchemaResolutionError."""
    resolved = resolve_schema("quantdiff.models:ModelTarget")
    assert resolved is ModelTarget

    not_model = tmp_path / "plain.py"
    not_model.write_text("class NotPydantic:\n    pass\n", encoding="utf-8")

    with pytest.raises(SchemaResolutionError, match="does not exist"):
        resolve_schema("missing.py:Invoice", base_dir=tmp_path)

    with pytest.raises(SchemaResolutionError, match="not found"):
        resolve_schema("plain.py:MissingClass", base_dir=tmp_path)

    with pytest.raises(SchemaResolutionError, match="not a Pydantic BaseModel subclass"):
        resolve_schema("plain.py:NotPydantic", base_dir=tmp_path)

    with pytest.raises(SchemaResolutionError, match="not a Pydantic BaseModel subclass"):
        resolve_schema("pydantic:BaseModel")

    with pytest.raises(SchemaResolutionError, match="Invalid schema reference"):
        resolve_schema("schemas.py")


def test_resolve_suite_schemas(tmp_path: Path) -> None:
    """resolve_suite_schemas resolves and deduplicates schemas relative to suite_path."""
    (tmp_path / "schemas.py").write_text(
        "from pydantic import BaseModel\nclass Receipt(BaseModel):\n    total: float\n",
        encoding="utf-8",
    )
    suite_path = tmp_path / "eval.yaml"
    suite_path.write_text(
        "suite: schema-suite\n"
        "cases:\n"
        "  - id: c1\n"
        "    prompt: one\n"
        "    assertions:\n"
        "      - type: json_schema\n"
        "        schema: schemas.py:Receipt\n"
        "      - type: json_schema\n"
        "  - id: c2\n"
        "    prompt: two\n"
        "    assertions:\n"
        "      - type: json_schema\n"
        "        schema: schemas.py:Receipt\n",
        encoding="utf-8",
    )
    suite = load_suite(suite_path)
    schemas = resolve_suite_schemas(suite, suite_path)

    assert list(schemas.keys()) == ["schemas.py:Receipt"]
    assert "total" in schemas["schemas.py:Receipt"].model_fields
