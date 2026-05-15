"""OpenAI-compatible API backend for Hermes Agent.

Works with any OpenAI-compatible server: vLLM, text-generation-inference,
LocalAI, LM Studio, or the OpenAI API itself.
"""

from typing import Any, Dict, List, Optional

from hermes_agent.backends.base import BaseBackend


class OpenAICompatBackend(BaseBackend):
    """Backend that uses the OpenAI Python client for inference.

    Compatible with any server implementing the OpenAI chat completions API.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        api_key: Optional[str] = None,
        model: str = "NousResearch/Hermes-3-Llama-3.1-8B",
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ):
        """Initialize the OpenAI-compatible backend.

        Args:
            base_url: API base URL (e.g., http://localhost:8000/v1 for vLLM).
            api_key: API key for authentication.
            model: Model name as recognized by the server.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.
        """
        from openai import OpenAI

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key or "not-needed",
        )

    def generate(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
        """Generate a completion using the OpenAI-compatible API.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.
            **kwargs: Override generation parameters.

        Returns:
            The generated text response.

        Raises:
            openai.APIError: If the API call fails.
        """
        response = self.client.chat.completions.create(
            model=kwargs.get("model", self.model),
            messages=messages,
            temperature=kwargs.get("temperature", self.temperature),
            max_tokens=kwargs.get("max_tokens", self.max_tokens),
        )

        return response.choices[0].message.content or ""
