"""Staff tool: conversations handed to a human (Step 6).

    python -m scripts.handoffs_cli                        # list open tickets
    python -m scripts.handoffs_cli show 3                 # full summary of ticket 3
    python -m scripts.handoffs_cli close 3 --note "..."   # close it; the bot answers that chat again

While a ticket is open the bot steps back: new customer messages are added to the ticket.
Closing it hands the conversation back to the bot (see app/handoffs.py).
"""
import argparse
import sys
from datetime import datetime, timezone

from app import tools
from app.graph.builder import build_graph, postgres_checkpointer
from app.handoffs import close_and_release
from app.mcp_client import MCPServerUnavailable


def _age(created_at: str) -> str:
    minutes = int((datetime.now(timezone.utc) - datetime.fromisoformat(created_at)).total_seconds() // 60)
    return f"{minutes} min" if minutes < 120 else f"{minutes // 60} h"


def _problem(summary: str) -> str:
    line = next((ln for ln in summary.splitlines() if ln.startswith("Problem:")), summary)
    line = line.removeprefix("Problem:").strip()
    return line if len(line) <= 60 else line[:57] + "..."


def list_open() -> int:
    result = tools.list_open_tickets()
    if not result["ok"]:
        print(f"Error: {result['message']}")
        return 1
    tickets = result["tickets"]
    if not tickets:
        print("No open handoff tickets.")
        return 0
    print(f"{'ID':>4}  {'AGE':>6}  {'REASON':<18} {'CUSTOMER':<28} {'THREAD':<18} PROBLEM")
    for t in tickets:
        print(
            f"{t['ticket_id']:>4}  {_age(t['created_at']):>6}  {t['reason']:<18} "
            f"{(t['customer_email'] or '-'):<28} {t['thread_id']:<18} {_problem(t['summary'])}"
        )
    print("\nDetails: python -m scripts.handoffs_cli show <ID>")
    print('Close:   python -m scripts.handoffs_cli close <ID> --note "what was done"')
    return 0


def show(ticket_id: int) -> int:
    result = tools.get_ticket(ticket_id)
    if not result["ok"]:
        print(f"Error: {result['message']}")
        return 1
    print(f"Ticket #{result['ticket_id']} ({result['status']}), thread {result['thread_id']}, "
          f"opened {_age(result['created_at'])} ago\n")
    print(result["summary"])
    if result["close_note"]:
        print(f"\nClose note: {result['close_note']}")
    print(f"\nRead the full chat: python -m scripts.chat_cli --thread {result['thread_id']}")
    return 0


def close(ticket_id: int, note: str | None) -> int:
    with postgres_checkpointer() as checkpointer:
        # Same graph + checkpointer as the chat, so we can edit that conversation's saved state.
        outcome = close_and_release(build_graph(checkpointer), ticket_id, note)
    print(outcome.message)
    return 0 if outcome.ok else 1


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # ₹ and other symbols in summaries on Windows
    parser = argparse.ArgumentParser(description="List, read and close handoff tickets.")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("list", help="list open tickets (default)")
    p = sub.add_parser("show", help="show a ticket's full summary")
    p.add_argument("ticket_id", type=int)
    p = sub.add_parser("close", help="close a ticket and hand the chat back to the bot")
    p.add_argument("ticket_id", type=int)
    p.add_argument("--note", help="what the human did (kept on the ticket)")
    args = parser.parse_args()

    if args.command == "show":
        return show(args.ticket_id)
    if args.command == "close":
        return close(args.ticket_id, args.note)
    return list_open()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except MCPServerUnavailable as exc:  # the graph loads its tools from the MCP server
        sys.exit(f"Error: {exc}")
