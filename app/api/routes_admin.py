"""Staff endpoints: refund approvals and handoff tickets (the web version of the two CLIs).

They reuse app.approvals.apply_decision and app.handoffs.close_and_release, so a decision
made in the browser does exactly what the CLI does: it RESUMES the paused conversation (or
hands the chat back to the bot), not just an UPDATE in the database.

`dependencies=[Depends(require_admin)]` on the router = every route below needs X-Admin-Key.
"""
from fastapi import APIRouter, Depends, HTTPException, status
from langgraph.graph.state import CompiledStateGraph

from app import tools
from app.api.deps import get_graph, require_admin
from app.api.schemas import ApprovalDecisionIn, CloseOut, CloseTicketIn, DecisionOut
from app.approvals import apply_decision
from app.handoffs import close_and_release

router = APIRouter(tags=["staff"], dependencies=[Depends(require_admin)])


def _unwrap(result: dict) -> dict:
    """Our tools return {"ok": False, "error": code}; turn that into a proper HTTP error."""
    if result["ok"]:
        return result
    error = result["error"]
    if error.endswith("_not_found"):
        code = status.HTTP_404_NOT_FOUND
    elif error == "invalid_input":
        code = status.HTTP_422_UNPROCESSABLE_CONTENT
    else:  # database_error etc.: our side is broken, not the request
        code = status.HTTP_503_SERVICE_UNAVAILABLE
    raise HTTPException(code, result["message"])


@router.get("/approvals")
def list_approvals() -> list[dict]:
    """Refunds waiting for a decision, oldest first."""
    return _unwrap(tools.list_pending_refunds())["refunds"]


@router.post("/approvals/{refund_id}", response_model=DecisionOut)
def decide(
    refund_id: int, body: ApprovalDecisionIn, graph: CompiledStateGraph = Depends(get_graph)
) -> DecisionOut:
    refund = _unwrap(tools.get_refund(refund_id))  # unknown id -> 404
    if refund["status"] != "pending_approval":
        # 409 Conflict: the request is fine, but the refund's current state doesn't allow it.
        raise HTTPException(status.HTTP_409_CONFLICT, f"Refund {refund_id} is already {refund['status']}.")

    outcome = apply_decision(graph, refund_id, "approved" if body.approve else "rejected", body.note)
    if not outcome.ok:
        # Someone else decided between our check and apply_decision (decide_refund locks the row).
        raise HTTPException(status.HTTP_409_CONFLICT, outcome.message)
    return DecisionOut(
        refund_id=refund_id,
        status=tools.get_refund(refund_id)["status"],
        customer_notified=outcome.resumed_chat,
        customer_message=outcome.customer_message,
        message=outcome.message,
    )


@router.get("/handoffs")
def list_handoffs() -> list[dict]:
    """Open handoff tickets with their summaries, longest waiting first."""
    return _unwrap(tools.list_open_tickets())["tickets"]


@router.post("/handoffs/{ticket_id}/close", response_model=CloseOut)
def close(
    ticket_id: int, body: CloseTicketIn | None = None, graph: CompiledStateGraph = Depends(get_graph)
) -> CloseOut:
    _unwrap(tools.get_ticket(ticket_id))  # unknown id -> 404
    outcome = close_and_release(graph, ticket_id, body.note if body else None)
    if not outcome.ok:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, outcome.message)
    return CloseOut(ticket_id=ticket_id, released_chat=outcome.released_chat, message=outcome.message)
