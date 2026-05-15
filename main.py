"""Hermes Agent - Interactive REPL entry point.

Loads configuration, initializes the OpenAI-compatible backend,
registers tools, and starts an interactive chat loop.
"""

import sys

from hermes_agent.agent import HermesAgent
from hermes_agent.backends.openai_compat_backend import OpenAICompatBackend
from hermes_agent.config import Config
from hermes_agent.tools.registry import ToolRegistry
from tools.calculator import register_tools as register_calculator


WELCOME_MESSAGE = """
========================================
  Hermes Agent - Interactive Chat
========================================

Backend: {backend}
Model:   {model}
Provider URL: {base_url}

Commands:
  /reset   - Clear conversation history
  /tools   - List available tools
  /help    - Show this message
  /quit    - Exit the agent (or press Ctrl+C)

Type your message and press Enter to chat.
========================================
"""


def print_help():
    """Print available commands."""
    print("""
Commands:
  /reset   - Clear conversation history
  /tools   - List available tools
  /help    - Show this message
  /quit    - Exit the agent (or press Ctrl+C)
""")


def main():
    """Run the Hermes Agent interactive REPL."""
    # Load configuration
    config = Config(config_path="config.yaml", env_path=".env")

    # Check for API key
    if not config.openai_api_key or config.openai_api_key == "placeholder-replace-with-your-key":
        print("WARNING: No API key configured.")
        print("Edit .env and set OPENAI_API_KEY to your Together AI / OpenRouter key.")
        print("Get a key at: https://api.together.xyz or https://openrouter.ai")
        print()

    # Initialize the backend
    backend = OpenAICompatBackend(
        base_url=config.openai_base_url,
        api_key=config.openai_api_key,
        model=config.model,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
    )

    # Set up tool registry and register tools
    registry = ToolRegistry()
    register_calculator(registry)

    # Create the agent
    agent = HermesAgent(
        backend=backend,
        registry=registry,
        max_depth=config.max_depth,
        verbose="--verbose" in sys.argv,
    )

    # Print welcome message
    print(WELCOME_MESSAGE.format(
        backend=config.backend,
        model=config.model,
        base_url=config.openai_base_url,
    ))

    # Handle --help flag
    if "--help" in sys.argv or "-h" in sys.argv:
        print("Usage: python main.py [--verbose]")
        print()
        print("Options:")
        print("  --verbose    Print debug information during agent execution")
        print("  --help, -h   Show this help message and exit")
        sys.exit(0)

    # Interactive REPL loop
    try:
        while True:
            try:
                user_input = input("\nYou: ").strip()
            except EOFError:
                print("\nGoodbye!")
                break

            if not user_input:
                continue

            # Handle commands
            if user_input.startswith("/"):
                command = user_input.lower()
                if command == "/quit" or command == "/exit":
                    print("Goodbye!")
                    break
                elif command == "/reset":
                    agent.reset()
                    print("Conversation history cleared.")
                    continue
                elif command == "/tools":
                    tools = registry.list_tools()
                    if tools:
                        print("Available tools:")
                        for tool in tools:
                            print(f"  - {tool}")
                    else:
                        print("No tools registered.")
                    continue
                elif command == "/help":
                    print_help()
                    continue
                else:
                    print(f"Unknown command: {user_input}")
                    print("Type /help for available commands.")
                    continue

            # Send to agent
            try:
                response = agent.run(user_input)
                print(f"\nHermes: {response}")
            except Exception as e:
                print(f"\nError: {e}")
                print("Make sure your API key is configured correctly in .env")

    except KeyboardInterrupt:
        print("\n\nGoodbye!")
        sys.exit(0)


if __name__ == "__main__":
    main()
