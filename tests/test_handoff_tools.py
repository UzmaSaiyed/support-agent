"""Handoff ticket functions (Step 6), straight against the test database. No LLM."""
import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from app import tools
from app.db.database import SessionLocal
from app.db.models import HandoffReason, HandoffTicket, TicketStatus


def count_tickets(thread_id: str) -> int:
    with SessionLocal() as session:
        return session.scalar(select(func.count()).where(HandoffTicket.thread_id == thread_id))


def test_open_ticket_creates_row():
    r = tools.open_handoff_ticket("t-1", "angry", "Reason: angry", customer_email=" Priya@Example.com ")
    assert r["ok"] and r["already_open"] is False
    assert r["status"] == "open" and r["reason"] == "angry"
    assert r["customer_email"] == "priya@example.com"  # cleaned by the same Email type as the tools


def test_second_open_on_same_thread_updates_instead_of_inserting():
    first = tools.open_handoff_ticket("t-2", "angry", "first summary")
    second = tools.open_handoff_ticket("t-2", "repeated_failures", "newer summary", "meera.joshi@example.com")

    assert second["ok"] and second["already_open"] is True
    assert second["ticket_id"] == first["ticket_id"]
    assert second["summary"] == "newer summary"
    assert second["reason"] == "angry"  # why it FIRST went to a human
    assert second["customer_email"] == "meera.joshi@example.com"  # learned later, kept
    assert count_tickets("t-2") == 1


def test_database_refuses_two_open_tickets_for_one_thread():
    """The partial unique index works even if code skips the check (e.g. a race)."""
    tools.open_handoff_ticket("t-3", "angry", "summary")
    with SessionLocal() as session:
        session.add(HandoffTicket(thread_id="t-3", reason=HandoffReason.angry, summary="dup",
                                  status=TicketStatus.open))
        with pytest.raises(IntegrityError):
            session.commit()


def test_closed_ticket_allows_a_new_open_one():
    first = tools.open_handoff_ticket("t-4", "angry", "summary")
    tools.close_ticket(first["ticket_id"], "sorted out")
    second = tools.open_handoff_ticket("t-4", "complaint", "a new problem")
    assert second["already_open"] is False and second["ticket_id"] != first["ticket_id"]
    assert count_tickets("t-4") == 2


def test_close_ticket_and_close_twice():
    t = tools.open_handoff_ticket("t-5", "technical", "summary")
    closed = tools.close_ticket(t["ticket_id"], "  reset the password  ")
    assert closed["ok"] and closed["already_closed"] is False
    assert closed["status"] == "closed" and closed["closed_at"] and closed["close_note"] == "reset the password"

    again = tools.close_ticket(t["ticket_id"])
    assert again["ok"] and again["already_closed"] is True
    assert again["close_note"] == "reset the password"  # not overwritten


def test_list_open_tickets_oldest_first_and_without_closed():
    a = tools.open_handoff_ticket("t-6", "angry", "a")
    b = tools.open_handoff_ticket("t-7", "angry", "b")
    c = tools.open_handoff_ticket("t-8", "angry", "c")
    tools.close_ticket(b["ticket_id"])
    ids = [t["ticket_id"] for t in tools.list_open_tickets()["tickets"]]
    assert ids == [a["ticket_id"], c["ticket_id"]]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"thread_id": "  ", "reason": "angry", "summary": "s"},
        {"thread_id": "t", "reason": "bored", "summary": "s"},
        {"thread_id": "t", "reason": "angry", "summary": ""},
        {"thread_id": "t", "reason": "angry", "summary": "s", "customer_email": "not-an-email"},
    ],
)
def test_bad_input_gives_invalid_input(kwargs):
    r = tools.open_handoff_ticket(**kwargs)
    assert r == {"ok": False, "error": "invalid_input", "message": r["message"]}


def test_unknown_ticket():
    assert tools.get_ticket(999)["error"] == "ticket_not_found"
    assert tools.close_ticket(999)["error"] == "ticket_not_found"
    assert tools.close_ticket(0)["error"] == "invalid_input"
