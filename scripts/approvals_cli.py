"""Staff tool: approve or reject pending refunds.

    python -m scripts.approvals_cli                          # list pending refunds
    python -m scripts.approvals_cli approve 12               # approve refund 12
    python -m scripts.approvals_cli reject 12 --note "..."   # reject, note is shown to the customer

Approving/rejecting RESUMES the customer's paused conversation (LangGraph interrupt +
Command(resume=...)), so the customer sees the result in their chat. This works even if
the chat script was closed, because the paused state is saved in Postgres.
"""
import argparse
import sys
from datetime import datetime, timezone

from app import tools
from app.approvals import apply_decision
from app.graph.builder import build_graph, postgres_checkpointer
from app.mcp_client import MCPServerUnavailable
from app.observability import flush_tracing


def _age(created_at: str) -> str:
    minutes = int((datetime.now(timezone.utc) - datetime.fromisoformat(created_at)).total_seconds() // 60)
    return f"{minutes} min" if minutes < 120 else f"{minutes // 60} h"


def list_pending() -> None:
    result = tools.list_pending_refunds()
    if not result["ok"]:
        print(f"Error: {result['message']}")
        return
    refunds = result["refunds"]
    if not refunds:
        print("No refunds waiting for approval.")
        return
    print(f"{'ID':>4}  {'ORDER':<9} {'AMOUNT (₹)':>11}  {'AGE':>6}  {'THREAD':<20} REASON")
    for r in refunds:
        print(
            f"{r['refund_id']:>4}  {r['order_id']:<9} {r['amount']:>11}  {_age(r['created_at']):>6}  "
            f"{(r['thread_id'] or '-'):<20} {r['reason']}"
        )
    print("\nApprove: python -m scripts.approvals_cli approve <ID>")
    print('Reject:  python -m scripts.approvals_cli reject <ID> --note "reason for the customer"')


def decide(refund_id: int, decision: str, note: str | None) -> int:
    with postgres_checkpointer() as checkpointer:
        # Same graph + same checkpointer tables as the chat, so we can load and resume
        # the customer's paused conversation from this separate process.
        graph = build_graph(checkpointer)
        outcome = apply_decision(graph, refund_id, decision, note)
    print(outcome.message)
    if outcome.customer_message:
        print(f"Customer was told: {outcome.customer_message}")
    return 0 if outcome.ok else 1


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # the ₹ sign on Windows consoles
    parser = argparse.ArgumentParser(description="Approve or reject pending refunds.")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("list", help="list pending refunds (default)")
    for name in ("approve", "reject"):
        p = sub.add_parser(name, help=f"{name} a pending refund")
        p.add_argument("refund_id", type=int)
        p.add_argument("--note", help="message for the customer (mainly for rejections)")
    args = parser.parse_args()

    if args.command in ("approve", "reject"):
        decision = "approved" if args.command == "approve" else "rejected"
        return decide(args.refund_id, decision, args.note)
    list_pending()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except MCPServerUnavailable as exc:  # the graph loads its tools from the MCP server
        sys.exit(f"Error: {exc}")
    finally:
        flush_tracing()  # Step 10: send the resumed run's trace before exiting
