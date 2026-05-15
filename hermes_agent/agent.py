"""Core agent loop for Hermes Agent.

Implements the iterative tool-calling agent:
1. Build prompt with system message + tools + conversation history
2. Call backend.generate()
3. Parse response for <tool_call> tags
4. If tool calls found, execute them and append results to history
5. Repeat until no more tool calls or max_depth reached
6. Return final response
"""

from typing import Any, Dict, List, Optional

from hermes_agent.backends.base import BaseBackend
from hermes_agent.prompts import build_system_prompt
from hermes_agent.tools.executor import ToolExecutor
from hermes_agent.tools.registry import ToolRegistry


class HermesAgent:
    """The main Hermes Agent that orchestrates the tool-calling loop.

    Supports both single-turn and multi-turn conversations with iterative
    tool calling up to a configurable max_depth.
    """

    def __init__(
        self,
        backend: BaseBackend,
        registry: ToolRegistry,
        max_depth: int = 5,
        verbose: bool = False,
    ):
        """Initialize the Hermes Agent.

        Args:
            backend: The inference backend to use for generation.
            registry: The tool registry with available tools.
            max_depth: Maximum number of tool-calling iterations.
            verbose: Whether to print debug information during execution.
        """
        self.backend = backend
        self.registry = registry
        self.executor = ToolExecutor(registry)
        self.max_depth = max_depth
        self.verbose = verbose
        self.conversation_history: List[Dict[str, str]] = []

    def _get_system_message(self) -> Dict[str, str]:
        """Build the system message with tool definitions.

        Returns:
            System message dict with role and content.
        """
        tools_schema = self.registry.get_tools_schema()
        system_prompt = build_system_prompt(tools_schema)
        return {"role": "system", "content": system_prompt}

    def _build_messages(self) -> List[Dict[str, str]]:
        """Build the full message list for the backend.

        Returns:
            List of messages including system prompt and conversation history.
        """
        messages = [self._get_system_message()]
        messages.extend(self.conversation_history)
        return messages

    def _log(self, message: str) -> None:
        """Print a debug message if verbose mode is enabled.

        Args:
            message: The message to print.
        """
        if self.verbose:
            print(f"[Agent] {message}")

    def run(self, user_input: str, **kwargs: Any) -> str:
        """Process a user message through the agent loop.

        This is the main entry point for single-turn interactions.
        The agent will iteratively call tools until it produces a final
        response without tool calls, or until max_depth is reached.

        Args:
            user_input: The user's message/query.
            **kwargs: Additional parameters passed to the backend.

        Returns:
            The agent's final text response.
        """
        # Add user message to history
        self.conversation_history.append(
            {"role": "user", "content": user_input}
        )

        # Iterative tool-calling loop
        for depth in range(self.max_depth):
            self._log(f"Iteration {depth + 1}/{self.max_depth}")

            # Build messages and generate
            messages = self._build_messages()
            response = self.backend.generate(messages, **kwargs)

            self._log(f"Response: {response[:200]}...")

            # Check for tool calls
            if not self.executor.has_tool_calls(response):
                # No tool calls - this is the final response
                self.conversation_history.append(
                    {"role": "assistant", "content": response}
                )
                return response

            # Execute tool calls
            self._log("Tool calls detected, executing...")
            results = self.executor.execute_all(response)
            formatted_results = self.executor.format_results(results)

            self._log(f"Tool results: {formatted_results[:200]}...")

            # Add assistant response and tool results to history
            self.conversation_history.append(
                {"role": "assistant", "content": response}
            )
            self.conversation_history.append(
                {"role": "tool", "content": formatted_results}
            )

        # Max depth reached - generate one final response without tools
        self._log("Max depth reached, generating final response...")
        messages = self._build_messages()
        final_response = self.backend.generate(messages, **kwargs)
        self.conversation_history.append(
            {"role": "assistant", "content": final_response}
        )
        return final_response

    def chat(self, user_input: str, **kwargs: Any) -> str:
        """Alias for run() - process a message in multi-turn conversation.

        Args:
            user_input: The user's message/query.
            **kwargs: Additional parameters passed to the backend.

        Returns:
            The agent's response.
        """
        return self.run(user_input, **kwargs)

    def reset(self) -> None:
        """Clear the conversation history for a fresh start."""
        self.conversation_history.clear()

    def get_history(self) -> List[Dict[str, str]]:
        """Get the current conversation history.

        Returns:
            List of message dicts in the conversation.
        """
        return list(self.conversation_history)
