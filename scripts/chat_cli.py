"""Chat with the order agent in the terminal.

    python -m scripts.chat_cli              # chat (tool calls are shown in grey)
    python -m scripts.chat_cli --quiet      # hide tool calls
    python -m scripts.chat_cli --show-tools # print what the model sees about the tools, then exit

Type 'exit' or press Ctrl+C to quit. Memory lasts only while the script runs
(Step 4 adds saved conversations).
"""
import argparse
import json
import os
import sys

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

from app.agents.lc_tools import ORDER_AGENT_TOOLS
from app.agents.order_agent import run_order_agent
from app.config import settings

GREY, RESET = "\033[90m", "\033[0m"


def show_tools() -> None:
    # This is (almost exactly) the JSON that bind_tools sends to the model with every request.
    # The model decides which tool to call ONLY from these names, descriptions and schemas.
    for tool in ORDER_AGENT_TOOLS:
        print(json.dumps(convert_to_openai_tool(tool), indent=2))


def print_tool_call(name: str, args: dict, result: dict) -> None:
    status = "ok" if result.get("ok") else f"error: {result.get('error')}"
    print(f"{GREY}  [tool] {name}({json.dumps(args)}) -> {status}{RESET}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the order agent.")
    parser.add_argument("--quiet", action="store_true", help="hide tool calls")
    parser.add_argument("--show-tools", action="store_true", help="print tool schemas and exit")
    args = parser.parse_args()

    # The ₹ sign and other non-ASCII text can crash printing on some Windows consoles.
    sys.stdout.reconfigure(encoding="utf-8")
    # Old Windows consoles show colour codes as "[90m" junk; this (empty) command switches
    # them into the mode that understands colours. Harmless on other systems.
    os.system("")

    if args.show_tools:
        show_tools()
        return

    fallback = f", fallback {settings.llm_fallback_model}" if settings.llm_fallback_model else ""
    print(f"Order agent ({settings.llm_provider} / {settings.llm_model}{fallback}). Type 'exit' to quit.\n")
    history: list[BaseMessage] = []
    hook = None if args.quiet else print_tool_call

    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text.lower() in {"exit", "quit"}:
            break

        history.append(HumanMessage(text))
        try:
            new_messages = run_order_agent(history, on_tool_call=hook)
        except Exception as exc:  # noqa: BLE001
            # e.g. no internet, bad API key, rate limit. Keep the chat alive.
            history.pop()  # forget the unanswered question so history stays valid
            print(f"Bot: (error talking to the model: {type(exc).__name__}: {str(exc)[:200]})\n")
            continue

        history.extend(new_messages)
        print(f"Bot: {new_messages[-1].text}\n")


if __name__ == "__main__":
    main()
