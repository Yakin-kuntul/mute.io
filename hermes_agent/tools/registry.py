"""Tool registry for Hermes Agent.

Manages tool definitions (name, description, parameters) and their callable functions.
Tool definitions follow the OpenAI function schema format.
"""

import inspect
from typing import Any, Callable, Dict, List, Optional


class ToolRegistry:
    """Registry that stores tool definitions and their associated functions.

    Tools are defined using OpenAI function schema format:
    {
        "type": "function",
        "function": {
            "name": "tool_name",
            "description": "What the tool does",
            "parameters": {
                "type": "object",
                "properties": { ... },
                "required": [...]
            }
        }
    }
    """

    def __init__(self):
        """Initialize an empty tool registry."""
        self._tools: Dict[str, Dict[str, Any]] = {}
        self._functions: Dict[str, Callable] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        function: Callable,
    ) -> None:
        """Register a tool with its schema and callable function.

        Args:
            name: Unique tool name.
            description: Human-readable description of what the tool does.
            parameters: JSON Schema object describing the tool's parameters.
            function: The callable that implements the tool.
        """
        self._tools[name] = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
        }
        self._functions[name] = function

    def register_tool(
        self,
        name: Optional[str] = None,
        description: Optional[str] = None,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> Callable:
        """Decorator to register a function as a tool.

        Args:
            name: Tool name (defaults to function name).
            description: Tool description (defaults to function docstring).
            parameters: JSON Schema for parameters (auto-generated if not provided).

        Returns:
            Decorator function.
        """

        def decorator(func: Callable) -> Callable:
            tool_name = name or func.__name__
            tool_description = description or (inspect.getdoc(func) or "")
            tool_parameters = parameters or {
                "type": "object",
                "properties": {},
                "required": [],
            }
            self.register(tool_name, tool_description, tool_parameters, func)
            return func

        return decorator

    def get_function(self, name: str) -> Optional[Callable]:
        """Get the callable function for a registered tool.

        Args:
            name: The tool name.

        Returns:
            The callable function, or None if not found.
        """
        return self._functions.get(name)

    def get_tools_schema(self) -> List[Dict[str, Any]]:
        """Get all tool definitions in OpenAI function schema format.

        Returns:
            List of tool definition dicts.
        """
        return list(self._tools.values())

    def list_tools(self) -> List[str]:
        """Get a list of all registered tool names.

        Returns:
            List of tool name strings.
        """
        return list(self._tools.keys())

    def has_tool(self, name: str) -> bool:
        """Check if a tool is registered.

        Args:
            name: The tool name to check.

        Returns:
            True if the tool exists in the registry.
        """
        return name in self._tools
