"""YAML suite loader, target shorthand parser, and Pydantic schema resolver."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import yaml
from pydantic import BaseModel, ValidationError

from llmcmp.models import BackendKind, EvalSuite, JsonSchemaAssertion, ModelTarget

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_LLAMACPP_URL = "http://127.0.0.1:8080"
DEFAULT_OPENAI_BASE_URL = "http://127.0.0.1:1234/v1"


class ConfigLoadError(Exception):
    """Base error for YAML suite, target, and schema loading failures."""


class TargetResolutionError(ConfigLoadError):
    """Raised when a model target specification cannot be resolved."""


class SchemaResolutionError(ConfigLoadError):
    """Raised when a Pydantic schema reference cannot be imported or validated."""


def _normalize_base_url(url: str, *, allow_scheme_prepend: bool = False) -> str:
    """Strip whitespace and trailing slashes, optionally prepending http://."""
    cleaned = url.strip()
    if allow_scheme_prepend and not cleaned.startswith(("http://", "https://")):
        cleaned = f"http://{cleaned}"
    return cleaned.rstrip("/")


def _default_base_url(backend: BackendKind, env: Mapping[str, str]) -> str:
    """Resolve the default base URL for a backend using environment fallbacks."""
    if backend == BackendKind.OLLAMA:
        raw = (env.get("OLLAMA_HOST") or "").strip()
        if not raw:
            return DEFAULT_OLLAMA_URL
        return _normalize_base_url(raw, allow_scheme_prepend=True)

    if backend == BackendKind.LLAMACPP:
        raw = (env.get("LLAMACPP_URL") or "").strip()
        return _normalize_base_url(raw or DEFAULT_LLAMACPP_URL)

    raw = (env.get("OPENAI_BASE_URL") or "").strip()
    return _normalize_base_url(raw or DEFAULT_OPENAI_BASE_URL)


def _format_validation_error(exc: ValidationError) -> str:
    """Format Pydantic ValidationError entries as `<field.path>: <message>`."""
    lines: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ())) or "<root>"
        msg = err.get("msg", "Invalid value")
        lines.append(f"{loc}: {msg}")
    return "; ".join(lines)


def load_suite(path: str | Path) -> EvalSuite:
    """Load and validate an EvalSuite from a YAML file."""
    suite_path = Path(path)
    try:
        content = suite_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigLoadError(f"Failed to read suite file '{suite_path}': {exc}") from exc

    try:
        raw = yaml.safe_load(content)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        location = f" at line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""
        raise ConfigLoadError(f"Invalid YAML syntax in '{suite_path}'{location}: {exc}") from exc

    if raw is None:
        raise ConfigLoadError(f"Suite file '{suite_path}' is empty.")
    if not isinstance(raw, dict):
        raise ConfigLoadError(
            f"Suite file '{suite_path}' must have a YAML mapping at the root, "
            f"got {type(raw).__name__}."
        )

    try:
        return EvalSuite.model_validate(raw)
    except ValidationError as exc:
        formatted = _format_validation_error(exc)
        raise ConfigLoadError(
            f"Invalid suite configuration in '{suite_path}': {formatted}"
        ) from exc


def filter_suite_cases(suite: EvalSuite, patterns: Sequence[str]) -> EvalSuite:
    """Filter `suite.cases` by substring match on `case.id` (or optional `case.tags`)."""
    terms = [part.strip().lower() for raw in patterns for part in raw.split(",") if part.strip()]
    if not terms:
        return suite

    matched = []
    for case in suite.cases:
        haystacks = [case.id.lower()]
        raw_tags = getattr(case, "tags", None)
        if raw_tags:
            haystacks.extend(str(tag).lower() for tag in raw_tags)
        if any(term in hay for term in terms for hay in haystacks):
            matched.append(case)

    if not matched:
        available = ", ".join(case.id for case in suite.cases)
        raise ValueError(
            f"No test cases matched filter '{', '.join(terms)}'. Available case IDs: {available}"
        )

    return suite.model_copy(update={"cases": matched})


def resolve_target(
    spec: str,
    suite: EvalSuite | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> ModelTarget:
    """Resolve a named YAML target or CLI shorthand (`backend:model[@http(s)://url]`)."""
    cleaned = spec.strip()
    if not cleaned:
        raise TargetResolutionError("Target specification cannot be empty.")

    if suite is not None and cleaned in suite.targets:
        target = suite.targets[cleaned]
        updates: dict[str, str] = {}
        if target.alias is None:
            updates["alias"] = cleaned
        normalized_url = _normalize_base_url(target.base_url)
        if normalized_url != target.base_url:
            updates["base_url"] = normalized_url
        return target.model_copy(update=updates) if updates else target

    backend_str, sep, remainder = cleaned.partition(":")
    valid_backends = ", ".join(kind.value for kind in BackendKind)
    if not sep:
        raise TargetResolutionError(
            f"Invalid target '{cleaned}': expected named target or '<backend>:<model>' "
            f"(valid backends: {valid_backends}; example: 'ollama:llama3.2:3b-q4')."
        )

    try:
        backend = BackendKind(backend_str.strip())
    except ValueError as exc:
        raise TargetResolutionError(
            f"Unknown backend '{backend_str.strip()}' in target '{cleaned}'. "
            f"Valid backends: {valid_backends} (example: 'llamacpp:qwen-7b@http://127.0.0.1:8080')."
        ) from exc

    before_at, at_sep, after_at = remainder.rpartition("@")
    if at_sep and after_at.strip().startswith(("http://", "https://")):
        model_name = before_at.strip()
        explicit_url = after_at.strip()
    else:
        model_name = remainder.strip()
        explicit_url = None

    if not model_name:
        raise TargetResolutionError(f"Missing model name in target '{cleaned}'.")

    env_map = os.environ if env is None else env
    if explicit_url is not None:
        base_url = _normalize_base_url(explicit_url)
        if base_url in ("http:", "https:"):
            raise TargetResolutionError(f"Invalid base URL '{explicit_url}' in target '{cleaned}'.")
    else:
        base_url = _default_base_url(backend, env_map)

    api_key = (
        (env_map.get("OPENAI_API_KEY") or None) if backend == BackendKind.OPENAI_COMPAT else None
    )
    return ModelTarget(
        backend=backend,
        model=model_name,
        base_url=base_url,
        api_key=api_key,
    )


def resolve_judge_target(
    suite: EvalSuite,
    cli_override: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> ModelTarget | None:
    """Resolve the judge ModelTarget from CLI override or suite configuration."""
    if cli_override is not None:
        return resolve_target(cli_override, suite=suite, env=env)
    if suite.judge is None:
        return None
    if isinstance(suite.judge.target, ModelTarget):
        normalized_url = _normalize_base_url(suite.judge.target.base_url)
        if normalized_url != suite.judge.target.base_url:
            return suite.judge.target.model_copy(update={"base_url": normalized_url})
        return suite.judge.target
    return resolve_target(suite.judge.target, suite=suite, env=env)


def resolve_schema(schema_ref: str, base_dir: Path | None = None) -> type[BaseModel]:
    """Resolve a Pydantic BaseModel class from `path/to/file.py:Class` or `pkg.mod:Class`."""
    cleaned = schema_ref.strip()
    source, sep, attr_name = cleaned.rpartition(":")
    source = source.strip()
    attr_name = attr_name.strip()
    if not sep or not source or not attr_name:
        raise SchemaResolutionError(
            f"Invalid schema reference '{schema_ref}': expected '<module_or_path>:<ClassName>'."
        )

    is_file_path = source.endswith(".py") or "/" in source or "\\" in source
    if is_file_path:
        raw_path = Path(source)
        root_dir = Path.cwd() if base_dir is None else base_dir
        resolved_path = (raw_path if raw_path.is_absolute() else root_dir / raw_path).resolve()
        if not resolved_path.is_file():
            raise SchemaResolutionError(
                f"Schema file '{resolved_path}' referenced by '{schema_ref}' does not exist."
            )

        digest = hashlib.sha256(str(resolved_path).encode("utf-8")).hexdigest()[:12]
        mod_name = f"_llmcmp_schema_{digest}"
        module = sys.modules.get(mod_name)
        if module is None:
            spec = importlib.util.spec_from_file_location(mod_name, resolved_path)
            if spec is None or spec.loader is None:
                raise SchemaResolutionError(
                    f"Could not create module spec for schema file '{resolved_path}'."
                )
            module = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = module
            try:
                spec.loader.exec_module(module)
            except Exception as exc:
                sys.modules.pop(mod_name, None)
                raise SchemaResolutionError(
                    f"Failed to import schema file '{resolved_path}': {exc}"
                ) from exc
    else:
        try:
            module = importlib.import_module(source)
        except Exception as exc:
            raise SchemaResolutionError(
                f"Failed to import schema module '{source}' for '{schema_ref}': {exc}"
            ) from exc

    try:
        candidate = getattr(module, attr_name)
    except AttributeError as exc:
        raise SchemaResolutionError(f"Schema class '{attr_name}' not found in '{source}'.") from exc

    if not (isinstance(candidate, type) and issubclass(candidate, BaseModel)) or (
        candidate is BaseModel
    ):
        raise SchemaResolutionError(
            f"Resolved object '{schema_ref}' is not a Pydantic BaseModel subclass."
        )

    return candidate


def resolve_suite_schemas(suite: EvalSuite, suite_path: str | Path) -> dict[str, type[BaseModel]]:
    """Resolve all unique `JsonSchemaAssertion.schema_ref` targets relative to `suite_path`."""
    base_dir = Path(suite_path).resolve().parent
    resolved: dict[str, type[BaseModel]] = {}
    for case in suite.cases:
        for assertion in case.assertions:
            if isinstance(assertion, JsonSchemaAssertion) and assertion.schema_ref is not None:
                ref = assertion.schema_ref
                if ref not in resolved:
                    resolved[ref] = resolve_schema(ref, base_dir=base_dir)
    return resolved


__all__ = [
    "DEFAULT_LLAMACPP_URL",
    "DEFAULT_OLLAMA_URL",
    "DEFAULT_OPENAI_BASE_URL",
    "ConfigLoadError",
    "SchemaResolutionError",
    "TargetResolutionError",
    "filter_suite_cases",
    "load_suite",
    "resolve_judge_target",
    "resolve_schema",
    "resolve_suite_schemas",
    "resolve_target",
]
