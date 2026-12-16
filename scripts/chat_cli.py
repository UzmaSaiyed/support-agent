"""Chat with the support graph in the terminal.

    python -m scripts.chat_cli                   # new conversation (prints its thread id)
    python -m scripts.chat_cli --thread demo-1   # continue (or start) conversation "demo-1"
    python -m scripts.chat_cli --quiet           # hide router decisions and tool calls
    python -m scripts.chat_cli --show-tools      # print what the model sees about the tools, then exit

Needs the MCP tool server (Step 7) running in another terminal: python -m app.mcp_server

The conversation is saved in Postgres after every step (checkpointer), so you can quit and
come back with the same --thread. Type 'exit' or press Ctrl+C to quit.

Handoff (Step 6): angry messages, asking for a person, complaints, technical problems or 2
failed turns in a row open a ticket (scripts.handoffs_cli). The bot then steps back until
staff close the ticket.

Refunds (Step 5): when a refund request is submitted, the conversation PAUSES at the
approval gate. Approve/reject it in another terminal with scripts.approvals_cli, then press
Enter here to see the result.
"""
import argparse
import json
import os
import sys
import uuid

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

from app import mcp_client
from app.config import settings
# Step 8: shared with the API, so the terminal and web chat behave the same.
from app.conversation import bot_texts, pending_approval
from app.graph.builder import build_graph, postgres_checkpointer
from app.observability import flush_tracing, observe_turn

GREY, RESET = "\033[90m", "\033[0m"


def show_tools() -> None:
    # This is (almost exactly) the JSON that bind_tools sends to the model with every request.
    # The model decides which tool to call ONLY from these names, descriptions and schemas.
    # Step 7: loaded from the MCP server, per agent (allow-list). thread_id is hidden.
    for agent, names in mcp_client.AGENT_TOOL_ALLOWLIST.items():
        print(f"=== {agent}: {', '.join(names) or '(no tools)'} ===")
        for tool in mcp_client.tools_for(agent):
            print(json.dumps(convert_to_openai_tool(tool), indent=2))


def grey(text: str) -> None:
    print(f"{GREY}  {text}{RESET}")


def print_update(node: str, update: dict) -> None:
    """Show what each node did (stream_mode="updates" gives {node_name: returned_dict})."""
    if node == "__interrupt__":
        return  # not a node: the graph paused (value is a tuple of Interrupts). Shown below.
    if node == "router":
        email = f" email={update['customer_email']}" if update.get("customer_email") else ""
        if update.get("intent") is None:
            grey("[router] all models failed (see warnings above); replied 'please try again'")
            return
        human = " wants_human" if update.get("wants_human") else ""
        grey(f"[router] intent={update['intent']} sentiment={update['sentiment']}{human}{email}")
        return
    if node == "assess_turn":
        grey(f"[assess_turn] failed turns in a row: {update['failed_attempts']}")
        return
    if node == "handoff" and update.get("handoff_ticket_id"):
        grey(f"[handoff] ticket #{update['handoff_ticket_id']} ({update['handoff_reason']}); "
             "see: python -m scripts.handoffs_cli")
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


def print_bot_messages(messages: list) -> None:
    for text in bot_texts(messages):
        print(f"Bot: {text}")
    print()


def show_waiting(request: dict) -> None:
    grey(f"[approval_gate] paused: refund #{request['refund_id']} is waiting for a human.")
    grey(f"  In another terminal: python -m scripts.approvals_cli approve {request['refund_id']}")
    grey("  Press Enter to check again, or type 'exit'.")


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
        seen = len(graph.get_state(config).values.get("messages", []))

        while True:
            if request := pending_approval(graph, config):
                # Paused at the approval gate. A new customer message can't go in now: the
                # graph is waiting for Command(resume=...) from a human, not for more input.
                show_waiting(request)
                try:
                    text = input("(waiting) ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if text in {"exit", "quit"}:
                    break
                if not pending_approval(graph, config):
                    # A human resumed the graph from another process; show what it added.
                    messages = graph.get_state(config).values["messages"]
                    print_bot_messages(messages[seen:])
                    seen = len(messages)
                continue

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
                # Step 10: trace this turn in Langfuse + save its tokens/cost (turn.config).
                with observe_turn(graph, thread_id, channel="cli", trace_input=text) as turn:
                    # We send ONLY the new message. The checkpointer loads the earlier ones,
                    # and the add_messages reducer appends this one to them.
                    for update in graph.stream(
                        {"messages": [HumanMessage(text)]}, turn.config, stream_mode="updates"
                    ):
                        for node, node_update in update.items():
                            if not args.quiet and node_update:
                                print_update(node, node_update)
                if not args.quiet:
                    u = turn.usage
                    trace = f", trace {turn.trace_id}" if turn.trace_id else ""
                    grey(f"[cost] {u.llm_calls} LLM calls, {u.input_tokens}+{u.output_tokens} tokens, "
                         f"${u.cost_usd:.6f}{trace}")
            except Exception as exc:  # noqa: BLE001
                # Model outages are handled inside the graph (polite reply). Getting here means
                # something else broke, e.g. the database is down. The customer sees a polite
                # message; the developer sees the technical detail in grey.
                print("Bot: Sorry, something went wrong on our side. Please try again in a moment.")
                grey(f"(error: {type(exc).__name__}: {str(exc)[:200]})")
                print()
                continue

            # Print every new bot text of this turn (e.g. a refund turn ends with the
            # agent's text AND the fixed "submitted" message).
            messages = graph.get_state(config).values["messages"]
            print_bot_messages(messages[seen:])
            seen = len(messages)


if __name__ == "__main__":
    try:
        main()
    except mcp_client.MCPServerUnavailable as exc:
        sys.exit(f"Error: {exc}")
    finally:
        # Traces go out in background batches; send the last turn's before the process ends.
        flush_tracing()
