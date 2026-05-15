"""Tool executor for Hermes Agent.

Parses <tool_call> tags from model output, validates arguments,
dispatches to registered tool functions, and formats results as <tool_response>.
"""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from hermes_agent.tools.registry import ToolRegistry


class ToolExecutor:
    """Executes tool calls parsed from model output.

    The Hermes model outputs tool calls in the format:
    <tool_call>
    {"name": "tool_name", "arguments": {"arg1": "value1"}}
    </tool_call>

    This executor parses those tags, validates the call against the registry,
    dispatches to the appropriate function, and returns formatted results.
    """

    # Regex pattern to match <tool_call>...</tool_call> blocks
    TOOL_CALL_PATTERN = re.compile(
        r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL
    )

    def __init__(self, registry: ToolRegistry):
        """Initialize the executor with a tool registry.

        Args:
            registry: The ToolRegistry containing registered tools.
        """
        self.registry = registry

    def parse_tool_calls(self, text: str) -> List[Dict[str, Any]]:
        """Parse all <tool_call> blocks from model output.

        Args:
            text: The raw model output text.

        Returns:
            List of parsed tool call dicts with 'name' and 'arguments' keys.
            Returns an empty list if no valid tool calls are found.
        """
        calls = []
        matches = self.TOOL_CALL_PATTERN.findall(text)

        for match in matches:
            try:
                call_data = json.loads(match.strip())
                if "name" in call_data:
                    # Ensure arguments key exists
                    if "arguments" not in call_data:
                        call_data["arguments"] = {}
                    calls.append(call_data)
            except json.JSONDecodeError:
                # Skip malformed tool calls
                continue

        return calls

    def has_tool_calls(self, text: str) -> bool:
        """Check if the text contains any tool call tags.

        Args:
            text: The model output text to check.

        Returns:
            True if at least one <tool_call> block is found.
        """
        return bool(self.TOOL_CALL_PATTERN.search(text))

    def execute_call(
        self, tool_call: Dict[str, Any]
    ) -> Tuple[str, Any, Optional[str]]:
        """Execute a single tool call.

        Args:
            tool_call: Dict with 'name' and 'arguments' keys.

        Returns:
            Tuple of (tool_name, result, error_message).
            error_message is None on success.
        """
        name = tool_call.get("name", "")
        arguments = tool_call.get("arguments", {})

        # Check if tool exists
        func = self.registry.get_function(name)
        if func is None:
            return name, None, f"Tool '{name}' is not registered."

        # Execute the tool function
        try:
            if isinstance(arguments, dict):
                result = func(**arguments)
            else:
                result = func(arguments)
            return name, result, None
        except Exception as e:
            return name, None, f"Error executing '{name}': {str(e)}"

    def execute_all(self, text: str) -> List[Dict[str, Any]]:
        """Parse and execute all tool calls in the text.

        Args:
            text: The model output containing tool call tags.

        Returns:
            List of result dicts with 'name', 'result', 'error' keys.
        """
        calls = self.parse_tool_calls(text)
        results = []

        for call in calls:
            name, result, error = self.execute_call(call)
            results.append(
                {
                    "name": name,
                    "result": result,
                    "error": error,
                }
            )

        return results

    def format_results(self, results: List[Dict[str, Any]]) -> str:
        """Format execution results as <tool_response> blocks.

        Args:
            results: List of result dicts from execute_all().

        Returns:
            Formatted string with <tool_response> tags for each result.
        """
        formatted_parts = []

        for result in results:
            if result["error"]:
                content = {"error": result["error"]}
            else:
                content = result["result"]

            response_data = json.dumps(
                {"name": result["name"], "content": content}
            )
            formatted_parts.append(
                f"<tool_response>\n{response_data}\n</tool_response>"
            )

        return "\n".join(formatted_parts)
