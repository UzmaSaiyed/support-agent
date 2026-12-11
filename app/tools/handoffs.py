"""Handoff tickets (Step 6): a conversation passed to a human, with a summary.

These are NOT LLM tools. The handoff node (graph code) opens tickets, and staff list/close
them with scripts/handoffs_cli.py. Same result shape as the other tools: ok()/fail().
"""
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.database import SessionLocal
from app.db.models import HandoffReason, HandoffTicket, TicketStatus
from app.tools._common import ToolResult, fail, iso, ok, safe_tool
from app.tools.schemas import CloseTicketInput, HandoffTicketInput, TicketIdInput


def _ticket_dict(t: HandoffTicket) -> dict:
    return {
        "ticket_id": t.id,
        "thread_id": t.thread_id,
        "customer_email": t.customer_email,
        "reason": t.reason.value,
        "summary": t.summary,
        "status": t.status.value,
        "created_at": iso(t.created_at),
        "updated_at": iso(t.updated_at),
        "closed_at": iso(t.closed_at),
        "close_note": t.close_note,
    }


def _open_ticket_for(session: Session, thread_id: str, lock: bool = False) -> HandoffTicket | None:
    query = select(HandoffTicket).where(
        HandoffTicket.thread_id == thread_id, HandoffTicket.status == TicketStatus.open
    )
    if lock:
        query = query.with_for_update()
    return session.scalars(query).one_or_none()


def _refresh(ticket: HandoffTicket, args: HandoffTicketInput) -> None:
    """The customer wrote again while the ticket is open: keep ONE ticket, newest summary."""
    ticket.summary = args.summary
    ticket.customer_email = args.customer_email or ticket.customer_email
    ticket.updated_at = datetime.now(timezone.utc)
    # The reason stays the original one: it says why the chat FIRST went to a human.


@safe_tool
def open_handoff_ticket(
    thread_id: str, reason: str, summary: str, customer_email: str | None = None
) -> ToolResult:
    """Open a ticket for this conversation, or update the one that is already open."""
    args = HandoffTicketInput(
        thread_id=thread_id, reason=reason, summary=summary, customer_email=customer_email
    )
    with SessionLocal() as session:
        existing = _open_ticket_for(session, args.thread_id, lock=True)
        if existing is not None:
            _refresh(existing, args)
            session.commit()
            return ok(**_ticket_dict(existing), already_open=True)

        ticket = HandoffTicket(
            thread_id=args.thread_id,
            customer_email=args.customer_email,
            reason=HandoffReason(args.reason),
            summary=args.summary,
            status=TicketStatus.open,
        )
        session.add(ticket)
        try:
            session.commit()
        except IntegrityError:
            # Another request opened a ticket for this thread at the same moment. The partial
            # unique index let only one INSERT win; update that one instead.
            session.rollback()
            existing = _open_ticket_for(session, args.thread_id, lock=True)
            if existing is None:
                raise  # a different integrity problem: safe_tool reports it
            _refresh(existing, args)
            session.commit()
            return ok(**_ticket_dict(existing), already_open=True)
        return ok(**_ticket_dict(ticket), already_open=False)


@safe_tool
def get_ticket(ticket_id: int) -> ToolResult:
    args = TicketIdInput(ticket_id=ticket_id)
    with SessionLocal() as session:
        ticket = session.get(HandoffTicket, args.ticket_id)
        if ticket is None:
            return fail("ticket_not_found", f"No handoff ticket with id {args.ticket_id}.")
        return ok(**_ticket_dict(ticket))


@safe_tool
def list_open_tickets() -> ToolResult:
    """Open tickets, oldest first (the customer who has waited longest comes first)."""
    with SessionLocal() as session:
        tickets = session.scalars(
            select(HandoffTicket)
            .where(HandoffTicket.status == TicketStatus.open)
            .order_by(HandoffTicket.created_at, HandoffTicket.id)
        ).all()
        return ok(tickets=[_ticket_dict(t) for t in tickets])


@safe_tool
def close_ticket(ticket_id: int, note: str | None = None) -> ToolResult:
    """Staff finished with this conversation. Closing twice is ok (already_closed=True)."""
    args = CloseTicketInput(ticket_id=ticket_id, note=note)
    with SessionLocal() as session:
        # Row lock: two staff members closing at once can't both write closed_at/note.
        ticket = session.scalars(
            select(HandoffTicket).where(HandoffTicket.id == args.ticket_id).with_for_update()
        ).one_or_none()
        if ticket is None:
            return fail("ticket_not_found", f"No handoff ticket with id {args.ticket_id}.")
        if ticket.status == TicketStatus.closed:
            return ok(**_ticket_dict(ticket), already_closed=True)
        ticket.status = TicketStatus.closed
        ticket.closed_at = datetime.now(timezone.utc)
        ticket.close_note = args.note
        session.commit()
        return ok(**_ticket_dict(ticket), already_closed=False)
