"""Ollama REST API backend for Hermes Agent.

Communicates with a local Ollama instance via the /api/chat endpoint.
"""

from typing import Any, Dict, List

import requests

from hermes_agent.backends.base import BaseBackend


class OllamaBackend(BaseBackend):
    """Backend that uses Ollama's REST API for inference.

    Ollama must be running locally or accessible at the configured host.
    Default endpoint: http://localhost:11434
    """

    def __init__(
        self,
        host: str = "http://localhost:11434",
        model: str = "hermes3",
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ):
        """Initialize the Ollama backend.

        Args:
            host: Ollama server URL.
            model: Model name as registered in Ollama.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.
        """
        self.host = host.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
        """Generate a completion using Ollama's /api/chat endpoint.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.
            **kwargs: Override generation parameters.

        Returns:
            The generated text response.

        Raises:
            requests.RequestException: If the API call fails.
        """
        url = f"{self.host}/api/chat"

        payload = {
            "model": kwargs.get("model", self.model),
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": kwargs.get("temperature", self.temperature),
                "num_predict": kwargs.get("max_tokens", self.max_tokens),
            },
        }

        response = requests.post(url, json=payload, timeout=120)
        response.raise_for_status()

        data = response.json()
        return data.get("message", {}).get("content", "")

    def generate_stream(self, messages: List[Dict[str, str]], **kwargs: Any):
        """Generate a streaming completion using Ollama's /api/chat endpoint.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.
            **kwargs: Override generation parameters.

        Yields:
            Text chunks as they are generated.

        Raises:
            requests.RequestException: If the API call fails.
        """
        url = f"{self.host}/api/chat"

        payload = {
            "model": kwargs.get("model", self.model),
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": kwargs.get("temperature", self.temperature),
                "num_predict": kwargs.get("max_tokens", self.max_tokens),
            },
        }

        response = requests.post(url, json=payload, stream=True, timeout=120)
        response.raise_for_status()

        for line in response.iter_lines():
            if line:
                import json

                chunk = json.loads(line)
                if "message" in chunk and "content" in chunk["message"]:
                    yield chunk["message"]["content"]
