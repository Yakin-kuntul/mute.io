"""System prompt templates for Hermes Agent.

Uses ChatML format with tool definitions in OpenAI function schema format.
The model is instructed to use <tool_call> tags for function calling.
"""

import json
from typing import Any, Dict, List


def build_system_prompt(tools_schema: List[Dict[str, Any]]) -> str:
    """Build the system prompt with tool definitions.

    Args:
        tools_schema: List of tool definitions in OpenAI function schema format.

    Returns:
        Complete system prompt string with tool instructions.
    """
    tools_json = json.dumps(tools_schema, indent=2)

    prompt = f"""You are a helpful AI assistant with access to tools. You are Hermes, made by NousResearch.

You have access to the following tools:

<tools>
{tools_json}
</tools>

When you need to use a tool, output your tool call in the following format:

<tool_call>
{{"name": "tool_name", "arguments": {{"arg1": "value1", "arg2": "value2"}}}}
</tool_call>

You may call multiple tools in sequence. After each tool call, you will receive the result in a <tool_response> tag. Use the tool results to formulate your final answer.

Important rules:
- Only use tools when necessary to answer the user's question
- Always provide a final text response after using tools
- If a tool call fails, explain the error and try an alternative approach
- Be concise and helpful in your responses"""

    return prompt


def format_tool_response(tool_name: str, result: Any) -> str:
    """Format a tool result for injection back into the conversation.

    Args:
        tool_name: Name of the tool that was called.
        result: The result returned by the tool.

    Returns:
        Formatted tool response string.
    """
    response_content = json.dumps({"name": tool_name, "content": result})
    return f"<tool_response>\n{response_content}\n</tool_response>"
