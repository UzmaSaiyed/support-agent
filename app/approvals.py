"""Human decisions on pending refunds (used by scripts/approvals_cli.py and tests).

The key idea: approving a refund is NOT just an UPDATE in the database. The customer's
conversation is paused at the approval_gate node (LangGraph interrupt), so we RESUME that
conversation with the decision. The gate node then updates the DB and tells the customer.
"""
from collections.abc import Sequence
from dataclasses import dataclass

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from app import tools
from app.observability import observe_turn


@dataclass
class DecisionOutcome:
    ok: bool
    resumed_chat: bool  # True if a paused conversation was continued
    message: str  # for the staff member (CLI output)
    customer_message: str | None = None  # what the customer was told, if a chat was resumed


def _paused_on_refund(graph: CompiledStateGraph, config: dict, refund_id: int) -> bool:
    """Is this conversation paused at the approval gate waiting for THIS refund?"""
    snapshot = graph.get_state(config)
    return any(
        isinstance(i.value, dict)
        and i.value.get("type") == "refund_approval"
        and i.value.get("refund_id") == refund_id
        for i in snapshot.interrupts
    )


def apply_decision(
    graph: CompiledStateGraph,
    refund_id: int,
    decision: str,
    note: str | None = None,
    *,
    trace_tags: Sequence[str] = (),
    trace_metadata: dict[str, str] | None = None,
) -> DecisionOutcome:
    """trace_tags/trace_metadata: extra Langfuse labels for the resume (e.g. the eval case)."""
    refund = tools.get_refund(refund_id)
    if not refund["ok"]:
        return DecisionOutcome(False, False, refund["message"])
    if refund["status"] != "pending_approval":
        return DecisionOutcome(False, False, f"Refund {refund_id} is already {refund['status']}.")

    thread_id = refund["thread_id"]
    config = {"configurable": {"thread_id": thread_id}}

    if thread_id and _paused_on_refund(graph, config, refund_id):
        # Resume the paused graph. interrupt() inside approval_gate now returns this dict
        # (validated against ApprovalDecision), and the node finishes the job.
        # Step 10: traced like a customer turn (tag "staff"), but it isn't one, so it doesn't
        # add to the conversation's turn count. The gate replies with a template (no LLM cost).
        with observe_turn(graph, thread_id, channel="staff", count_turn=False,
                          trace_input={"refund_id": refund_id, "decision": decision},
                          trace_tags=trace_tags, trace_metadata=trace_metadata) as turn:
            graph.invoke(Command(resume={"decision": decision, "note": note}), turn.config)
        last = graph.get_state(config).values["messages"][-1]
        final = tools.get_refund(refund_id)
        return DecisionOutcome(
            True, True, f"Refund {refund_id} is now {final['status']}.", customer_message=last.text
        )

    # No paused conversation (e.g. refund made by a script, or the thread was deleted):
    # still record the decision, but say that no customer was notified.
    result = tools.decide_refund(refund_id, decision, note)
    if not result["ok"]:
        return DecisionOutcome(False, False, result["message"])
    return DecisionOutcome(
        True,
        False,
        f"Refund {refund_id} is now {result['status']}. No paused conversation was found, "
        "so the customer was NOT notified.",
    )
