"""Closing handoff tickets (used by scripts/handoffs_cli.py and tests; Step 9's admin inbox too).

The key idea: closing a ticket is NOT just an UPDATE in the database. While a human owns the
chat, the conversation's saved state has needs_human=True, so the bot keeps stepping back.
Closing the ticket must ALSO change that saved state, or the bot would never answer again.
graph.update_state() edits a conversation's checkpoint from outside the graph.
"""
from dataclasses import dataclass

from langgraph.graph.state import CompiledStateGraph

from app import tools


@dataclass
class CloseOutcome:
    ok: bool
    released_chat: bool  # True if the conversation was handed back to the bot
    message: str  # for the staff member (CLI output)


def close_and_release(graph: CompiledStateGraph, ticket_id: int, note: str | None = None) -> CloseOutcome:
    result = tools.close_ticket(ticket_id, note)
    if not result["ok"]:
        return CloseOutcome(False, False, result["message"])

    config = {"configurable": {"thread_id": result["thread_id"]}}
    snapshot = graph.get_state(config)
    if not snapshot.values:
        # Ticket made outside a saved chat (script/test) or the thread was deleted.
        return CloseOutcome(True, False, f"Ticket {ticket_id} closed. No saved conversation was found.")

    if snapshot.values.get("handoff_ticket_id") not in (None, ticket_id):
        # The chat now belongs to a NEWER ticket; closing this old one must not release it.
        return CloseOutcome(True, False, f"Ticket {ticket_id} closed. The chat has a newer ticket, so it stays with a human.")

    # as_node="handoff": record this update as if the handoff node wrote it. LangGraph then
    # follows handoff's edge (-> END), so nothing runs now; the NEXT customer message starts
    # at the router as usual, and the bot answers again. Values are merged into the saved
    # state (only these keys change; messages stay as they are).
    graph.update_state(
        config,
        {"needs_human": False, "failed_attempts": 0, "handoff_ticket_id": None, "handoff_reason": None},
        as_node="handoff",
    )
    already = " (it was already closed)" if result["already_closed"] else ""
    return CloseOutcome(
        True, True, f"Ticket {ticket_id} closed{already}. The bot answers conversation {result['thread_id']} again."
    )
