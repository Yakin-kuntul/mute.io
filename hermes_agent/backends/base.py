"""Abstract base class for inference backends."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List


class BaseBackend(ABC):
    """Abstract base class for all inference backends.

    Each backend must implement the generate() method which takes
    a list of messages in ChatML format and returns a completion string.
    """

    @abstractmethod
    def generate(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
        """Generate a completion given a list of messages.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.
                     Roles are: 'system', 'user', 'assistant', 'tool'.
            **kwargs: Additional generation parameters (temperature, max_tokens, etc.).

        Returns:
            The generated text response from the model.
        """
        pass
