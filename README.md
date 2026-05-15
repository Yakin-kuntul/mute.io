# Hermes Agent

A lightweight AI agent framework powered by NousResearch Hermes 3 with tool/function calling support. Uses any OpenAI-compatible API (Together AI, OpenRouter, vLLM, etc.) for inference.

## Features

- **Tool Calling**: Hermes-style `<tool_call>` XML-based function calling with iterative execution
- **Multi-Backend Support**: OpenAI-compatible API, Ollama, HuggingFace Transformers
- **Interactive REPL**: Chat with the agent in your terminal
- **Extensible Tools**: Easy-to-add custom tools with JSON Schema definitions
- **Configurable**: YAML config + environment variables for flexible setup

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Your API Key

Copy the example environment file and add your API key:

```bash
cp .env.example .env
```

Edit `.env` and set your API key:

```
OPENAI_API_KEY=your-actual-api-key
OPENAI_BASE_URL=https://api.together.xyz/v1
```

### 3. Run the Agent

```bash
python main.py
```

Use `--verbose` to see debug output:

```bash
python main.py --verbose
```

## Supported Providers

| Provider | Base URL | Notes |
|----------|----------|-------|
| Together AI | `https://api.together.xyz/v1` | Default. Get a key at [together.ai](https://api.together.xyz) |
| OpenRouter | `https://openrouter.ai/api/v1` | Get a key at [openrouter.ai](https://openrouter.ai) |
| OpenAI | `https://api.openai.com/v1` | Use with GPT models |
| vLLM | `http://localhost:8000/v1` | Self-hosted |
| LM Studio | `http://localhost:1234/v1` | Local desktop app |

To switch providers, update `OPENAI_BASE_URL` in your `.env` file and change the `model` in `config.yaml` to one available on that provider.

## Configuration

### config.yaml

```yaml
backend: openai_compat
model: NousResearch/Hermes-3-Llama-3.1-8B
temperature: 0.7
max_tokens: 2048
max_depth: 5

openai_compat:
  base_url: https://api.together.xyz/v1
```

### Environment Variables (.env)

```
OPENAI_API_KEY=your-key-here
OPENAI_BASE_URL=https://api.together.xyz/v1
```

## Adding Custom Tools

1. Create a new file in the `tools/` directory:

```python
# tools/my_tool.py
from hermes_agent.tools.registry import ToolRegistry


def my_function(query: str) -> str:
    """Do something useful."""
    return f"Result for: {query}"


def register_tools(registry: ToolRegistry) -> None:
    registry.register(
        name="my_function",
        description="Does something useful with the given query.",
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The input query.",
                }
            },
            "required": ["query"],
        },
        function=my_function,
    )
```

2. Register your tool in `main.py`:

```python
from tools.my_tool import register_tools as register_my_tool

# After creating the registry:
register_my_tool(registry)
```

## Architecture

```
hermes_agent/
  agent.py          - Core agent loop (iterative tool calling)
  config.py         - Config loader (YAML + .env)
  prompts.py        - System prompt builder with tool injection
  backends/
    base.py         - Abstract backend interface
    openai_compat_backend.py - OpenAI-compatible API backend
    ollama_backend.py        - Ollama REST API backend
    huggingface_backend.py   - HuggingFace Transformers backend
  tools/
    registry.py     - Tool registration and schema management
    executor.py     - Tool call parsing and execution
tools/
  calculator.py     - Example calculator tool
main.py             - Entry point with interactive REPL
config.yaml         - Configuration file
```

## How It Works

1. The agent builds a system prompt containing tool definitions in JSON Schema format
2. User input is sent to the model via the configured backend
3. If the model outputs `<tool_call>` tags, the executor parses and runs the tool
4. Tool results are appended to the conversation as `<tool_response>` messages
5. The loop repeats until the model responds without tool calls or `max_depth` is reached

## License

MIT
