"""Configuration loader for Hermes Agent.

Reads settings from config.yaml and .env file.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from dotenv import load_dotenv


class Config:
    """Agent configuration loaded from config.yaml and environment variables."""

    def __init__(self, config_path: str = "config.yaml", env_path: str = ".env"):
        """Initialize configuration from YAML file and environment.

        Args:
            config_path: Path to the YAML configuration file.
            env_path: Path to the .env file for environment variables.
        """
        # Load .env file if it exists
        env_file = Path(env_path)
        if env_file.exists():
            load_dotenv(env_file)

        # Load YAML config
        self._config: Dict[str, Any] = {}
        config_file = Path(config_path)
        if config_file.exists():
            with open(config_file, "r") as f:
                self._config = yaml.safe_load(f) or {}

    @property
    def backend(self) -> str:
        """The backend to use: 'ollama', 'huggingface', or 'openai_compat'."""
        return self._config.get("backend", "ollama")

    @property
    def model(self) -> str:
        """The model name or path."""
        return self._config.get("model", "NousResearch/Hermes-3-Llama-3.1-8B")

    @property
    def temperature(self) -> float:
        """Sampling temperature."""
        return float(self._config.get("temperature", 0.7))

    @property
    def max_tokens(self) -> int:
        """Maximum tokens to generate."""
        return int(self._config.get("max_tokens", 2048))

    @property
    def max_depth(self) -> int:
        """Maximum tool-calling iterations before stopping."""
        return int(self._config.get("max_depth", 5))

    @property
    def ollama_host(self) -> str:
        """Ollama server host URL."""
        return os.environ.get(
            "OLLAMA_HOST",
            self._config.get("ollama", {}).get("host", "http://localhost:11434"),
        )

    @property
    def openai_api_key(self) -> Optional[str]:
        """OpenAI API key (or compatible API key)."""
        return os.environ.get("OPENAI_API_KEY")

    @property
    def openai_base_url(self) -> str:
        """OpenAI-compatible API base URL."""
        return os.environ.get(
            "OPENAI_BASE_URL",
            self._config.get("openai_compat", {}).get(
                "base_url", "http://localhost:8000/v1"
            ),
        )

    @property
    def hf_token(self) -> Optional[str]:
        """HuggingFace API token."""
        return os.environ.get("HF_TOKEN")

    @property
    def hf_quantize(self) -> bool:
        """Whether to use 4-bit quantization for HuggingFace models."""
        return self._config.get("huggingface", {}).get("quantize_4bit", False)

    @property
    def hf_device(self) -> str:
        """Device for HuggingFace models (auto, cpu, cuda)."""
        return self._config.get("huggingface", {}).get("device", "auto")

    def get(self, key: str, default: Any = None) -> Any:
        """Get a raw config value by key."""
        return self._config.get(key, default)
