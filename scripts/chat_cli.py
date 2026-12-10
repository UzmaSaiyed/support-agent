"""Chat with the support graph in the terminal.

    python -m scripts.chat_cli                   # new conversation (prints its thread id)
    python -m scripts.chat_cli --thread demo-1   # continue (or start) conversation "demo-1"
    python -m scripts.chat_cli --quiet           # hide router decisions and tool calls
    python -m scripts.chat_cli --show-tools      # print what the model sees about the tools, then exit

The conversation is saved in Postgres after every step (checkpointer), so you can quit and
come back with the same --thread. Type 'exit' or press Ctrl+C to quit.
"""
import argparse
import json
import os
import sys
import uuid

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

from app.agents.lc_tools import ORDER_AGENT_TOOLS, REFUND_AGENT_TOOLS
from app.config import settings
from app.graph.builder import build_graph, postgres_checkpointer

GREY, RESET = "\033[90m", "\033[0m"


def show_tools() -> None:
    # This is (almost exactly) the JSON that bind_tools sends to the model with every request.
    # The model decides which tool to call ONLY from these names, descriptions and schemas.
    seen = set()
    for tool in [*ORDER_AGENT_TOOLS, *REFUND_AGENT_TOOLS]:
        if tool.name not in seen:
            seen.add(tool.name)
            print(json.dumps(convert_to_openai_tool(tool), indent=2))


def grey(text: str) -> None:
    print(f"{GREY}  {text}{RESET}")


def print_update(node: str, update: dict) -> None:
    """Show what each node did (stream_mode="updates" gives {node_name: returned_dict})."""
    if node == "router":
        email = f" email={update['customer_email']}" if update.get("customer_email") else ""
        grey(f"[router] intent={update['intent']} sentiment={update['sentiment']}{email}")
        return
    for msg in update.get("messages", []):
        if isinstance(msg, AIMessage):
            for call in msg.tool_calls:
                grey(f"[{node}] calls {call['name']}({json.dumps(call['args'])})")
        elif isinstance(msg, ToolMessage):
            try:
                result = json.loads(msg.content)
                status = "ok" if result.get("ok") else f"error: {result.get('error')}"
            except (json.JSONDecodeError, AttributeError):
                status = "error: bad tool call"  # ToolNode's own error text, not our JSON
            grey(f"[{node}] {msg.name} -> {status}")


def show_resumed(graph, config: dict) -> None:
    messages = graph.get_state(config).values.get("messages", [])
    if not messages:
        return
    print(f"Resuming conversation ({len(messages)} saved messages). Last exchange:")
    texts = [m for m in messages if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and m.text)]
    for m in texts[-2:]:
        who = "You" if isinstance(m, HumanMessage) else "Bot"
        print(f"  {who}: {m.text}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the support graph.")
    parser.add_argument("--thread", help="conversation id; reuse it to continue a conversation")
    parser.add_argument("--quiet", action="store_true", help="hide router decisions and tool calls")
    parser.add_argument("--show-tools", action="store_true", help="print tool schemas and exit")
    args = parser.parse_args()

    # The ₹ sign can crash printing on some Windows consoles; os.system("") turns on colours.
    sys.stdout.reconfigure(encoding="utf-8")
    os.system("")

    if args.show_tools:
        show_tools()
        return

    thread_id = args.thread or f"cli-{uuid.uuid4().hex[:8]}"
    # thread_id picks WHICH saved conversation the checkpointer loads and saves.
    config = {"configurable": {"thread_id": thread_id}}

    with postgres_checkpointer() as checkpointer:
        graph = build_graph(checkpointer)
        print(f"Support bot ({settings.llm_provider} / {settings.llm_model}). Thread: {thread_id}")
        print(f"Continue later with: python -m scripts.chat_cli --thread {thread_id}\n")
        show_resumed(graph, config)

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

            try:
                # We send ONLY the new message. The checkpointer loads the earlier ones,
                # and the add_messages reducer appends this one to them.
                for update in graph.stream(
                    {"messages": [HumanMessage(text)]}, config, stream_mode="updates"
                ):
                    for node, node_update in update.items():
                        if not args.quiet and node_update:
                            print_update(node, node_update)
            except Exception as exc:  # noqa: BLE001
                # e.g. model overloaded / no internet. Keep the chat alive.
                print(f"Bot: (error: {type(exc).__name__}: {str(exc)[:200]})\n")
                continue

            reply = graph.get_state(config).values["messages"][-1]
            print(f"Bot: {reply.text}\n")


if __name__ == "__main__":
    main()
