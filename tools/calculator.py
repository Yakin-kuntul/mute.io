"""Calculator tool for basic math operations."""

import math
from typing import Union

from hermes_agent.tools.registry import ToolRegistry


def calculate(expression: str) -> Union[float, str]:
    """Safely evaluate a mathematical expression.

    Args:
        expression: A mathematical expression string (e.g., "2 + 3 * 4").

    Returns:
        The result of the calculation, or an error message.
    """
    # Allowed names for safe eval
    allowed_names = {
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "pow": pow,
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "pi": math.pi,
        "e": math.e,
        "log": math.log,
        "log10": math.log10,
    }

    try:
        # Use eval with restricted builtins for safety
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return float(result)
    except Exception as e:
        return f"Error evaluating expression: {str(e)}"


def register_tools(registry: ToolRegistry) -> None:
    """Register calculator tools with the given registry.

    Args:
        registry: The ToolRegistry to register tools with.
    """
    registry.register(
        name="calculate",
        description="Evaluate a mathematical expression. Supports basic arithmetic (+, -, *, /, **), trigonometric functions (sin, cos, tan), logarithms (log, log10), and constants (pi, e).",
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The mathematical expression to evaluate (e.g., '2 + 3 * 4', 'sqrt(16)', 'sin(pi/2)').",
                }
            },
            "required": ["expression"],
        },
        function=calculate,
    )
