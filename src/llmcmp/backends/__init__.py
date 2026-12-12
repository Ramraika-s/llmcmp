"""LLM inference backend adapters for llmcmp."""

from llmcmp.backends.base import BackendRequest, InferenceBackend, create_backend
from llmcmp.backends.llamacpp import LlamaCppBackend
from llmcmp.backends.ollama import OllamaBackend
from llmcmp.backends.openai_compat import OpenAICompatBackend

__all__ = [
    "BackendRequest",
    "InferenceBackend",
    "LlamaCppBackend",
    "OllamaBackend",
    "OpenAICompatBackend",
    "create_backend",
]
