"""Backend implementations for Hermes Agent.

Supported backends:
- Ollama (local REST API)
- HuggingFace Transformers (local model loading)
- OpenAI-compatible API (vLLM, text-generation-inference, etc.)
"""

from hermes_agent.backends.base import BaseBackend

__all__ = ["BaseBackend"]
