"""LLM inference backend adapters for quantdiff."""

from quantdiff.backends.base import BackendRequest, InferenceBackend, create_backend
from quantdiff.backends.llamacpp import LlamaCppBackend
from quantdiff.backends.ollama import OllamaBackend
from quantdiff.backends.openai_compat import OpenAICompatBackend

__all__ = [
    "BackendRequest",
    "InferenceBackend",
    "LlamaCppBackend",
    "OllamaBackend",
    "OpenAICompatBackend",
    "create_backend",
]
