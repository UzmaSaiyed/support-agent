"""Refund tools. The refund POLICY lives here, in code, not in any prompt.

initiate_refund only creates a refund request (status pending_approval).
It never pays money out: a human approves or rejects it later with decide_refund (Step 5).
"""
import hashlib
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.database import SessionLocal
from app.db.models import Order, OrderStatus, Refund, RefundStatus
from app.tools._common import ToolResult, fail, iso, money, ok, safe_tool
from app.tools.schemas import OrderIdInput, RefundDecisionInput, RefundIdInput, RefundInput

REFUND_WINDOW_DAYS = 30
# Rejected refunds don't use up the refundable amount; pending ones do, so the
# customer can't open 5 pending refunds that together exceed the order total.
COUNTED_STATUSES = (RefundStatus.pending_approval, RefundStatus.approved)


def _refund_dict(refund: Refund) -> dict:
    return {
        "refund_id": refund.id,
        "order_id": refund.order_id,
        "amount": money(refund.amount),
        "reason": refund.reason,
        "status": refund.status.value,
        "created_at": iso(refund.created_at),
        "decided_at": iso(refund.decided_at),
        "decision_note": refund.decision_note,
    }


def _already_refunded(session: Session, order_id: str) -> Decimal:
    total = session.scalar(
        select(func.coalesce(func.sum(Refund.amount), 0)).where(
            Refund.order_id == order_id, Refund.status.in_(COUNTED_STATUSES)
        )
    )
    return Decimal(total)


def _existing_by_key(session: Session, key: str) -> Refund | None:
    return session.scalars(select(Refund).where(Refund.idempotency_key == key)).one_or_none()


def _replay(existing: Refund, args: RefundInput) -> ToolResult:
    """Answer a repeated request that used an idempotency key we have already seen."""
    if existing.order_id != args.order_id or existing.amount != args.amount:
        # Same key but a different request: probably a bug in the caller. Refuse
        # rather than guess which one was meant.
        return fail(
            "idempotency_key_conflict",
            "This idempotency key was already used for a different refund request.",
        )
    return ok(**_refund_dict(existing), duplicate=True)


@safe_tool
def initiate_refund(
    order_id: str,
    amount: Decimal | str,
    reason: str,
    idempotency_key: str,
    thread_id: str | None = None,
) -> ToolResult:
    """Create a refund request (pending human approval) if the order is eligible.

    Policy (checked in code): order exists, is delivered, was delivered within
    30 days, and 0 < amount <= order total - already refunded.
    """
    args = RefundInput(
        order_id=order_id,
        amount=amount,
        reason=reason,
        idempotency_key=idempotency_key,
        thread_id=thread_id,
    )

    with SessionLocal() as session:
        # 1. Idempotency FIRST. If this is a retry of a request that already succeeded,
        #    return the original refund. (If we ran the policy checks first, the retry
        #    could fail with "amount exceeds refundable", because the first refund
        #    already used up the amount.)
        existing = _existing_by_key(session, args.idempotency_key)
        if existing is not None:
            return _replay(existing, args)

        # 2. Load the order and LOCK its row until we commit (SELECT ... FOR UPDATE).
        #    A second refund for the same order now waits here, so two requests can't
        #    both read "₹1000 left" and each refund ₹1000.
        order = session.scalars(
            select(Order).where(Order.id == args.order_id).with_for_update()
        ).one_or_none()
        if order is None:
            return fail("order_not_found", f"No order found with id {args.order_id}.")

        # 3. Only delivered orders can be refunded (shipped ones can still be cancelled/returned).
        if order.status != OrderStatus.delivered:
            return fail(
                "order_not_delivered",
                f"Order {order.id} is '{order.status.value}'. Only delivered orders can be refunded.",
            )

        # 4. Refund window.
        cutoff = datetime.now(timezone.utc) - timedelta(days=REFUND_WINDOW_DAYS)
        if order.delivered_at is None or order.delivered_at < cutoff:
            return fail(
                "refund_window_expired",
                f"Order {order.id} was delivered more than {REFUND_WINDOW_DAYS} days ago, "
                "so it is outside the refund window.",
            )

        # 5. Amount limit: never more than what is left to refund.
        remaining = order.total - _already_refunded(session, order.id)
        if args.amount > remaining:
            return fail(
                "amount_exceeds_refundable",
                f"Requested ₹{money(args.amount)} but only ₹{money(remaining)} "
                f"can still be refunded for order {order.id}.",
            )

        refund = Refund(
            order_id=order.id,
            amount=args.amount,
            reason=args.reason,
            status=RefundStatus.pending_approval,
            idempotency_key=args.idempotency_key,
            thread_id=args.thread_id,
        )
        session.add(refund)
        try:
            session.commit()  # also releases the row lock
        except IntegrityError:
            # Two requests with the same key raced past step 1 at the same time.
            # The UNIQUE constraint let only one insert win; return that one.
            session.rollback()
            existing = _existing_by_key(session, args.idempotency_key)
            if existing is None:
                raise  # some other integrity problem: let safe_tool report it
            return _replay(existing, args)

        return ok(**_refund_dict(refund), duplicate=False)


@safe_tool
def get_refund_status(order_id: str) -> ToolResult:
    """All refunds for an order, plus how much is refunded and how much is still refundable."""
    args = OrderIdInput(order_id=order_id)

    with SessionLocal() as session:
        order = session.get(Order, args.order_id)
        if order is None:
            return fail("order_not_found", f"No order found with id {args.order_id}.")

        refunds = session.scalars(
            select(Refund).where(Refund.order_id == order.id).order_by(Refund.created_at)
        ).all()
        refunded = _already_refunded(session, order.id)

        return ok(
            order_id=order.id,
            order_total=money(order.total),
            total_refunded=money(refunded),
            remaining_refundable=money(order.total - refunded),
            refunds=[_refund_dict(r) for r in refunds],
        )


@safe_tool
def decide_refund(refund_id: int, decision: str, note: str | None = None) -> ToolResult:
    """Record a HUMAN's decision on a pending refund. Never exposed to the LLM.

    Safe to call twice with the same decision (the approval gate node can re-run after a
    crash): the second call returns ok with already_decided=True and changes nothing.
    """
    args = RefundDecisionInput(refund_id=refund_id, decision=decision, note=note)

    with SessionLocal() as session:
        # Lock the row: two staff members clicking at the same moment can't both decide.
        refund = session.scalars(
            select(Refund).where(Refund.id == args.refund_id).with_for_update()
        ).one_or_none()
        if refund is None:
            return fail("refund_not_found", f"No refund found with id {args.refund_id}.")

        new_status = RefundStatus(args.decision)
        if refund.status != RefundStatus.pending_approval:
            if refund.status == new_status:
                return ok(**_refund_dict(refund), already_decided=True)
            return fail(
                "refund_already_decided",
                f"Refund {refund.id} was already {refund.status.value}; it can't be changed.",
            )

        refund.status = new_status
        refund.decided_at = datetime.now(timezone.utc)
        refund.decision_note = args.note
        session.commit()
        return ok(**_refund_dict(refund), already_decided=False)


@safe_tool
def get_refund(refund_id: int) -> ToolResult:
    """One refund by id, with its thread_id (for the approvals CLI)."""
    args = RefundIdInput(refund_id=refund_id)
    with SessionLocal() as session:
        refund = session.get(Refund, args.refund_id)
        if refund is None:
            return fail("refund_not_found", f"No refund found with id {args.refund_id}.")
        return ok(**_refund_dict(refund), thread_id=refund.thread_id)


@safe_tool
def list_pending_refunds() -> ToolResult:
    """All refunds waiting for a human, oldest first (for the approvals CLI)."""
    with SessionLocal() as session:
        refunds = session.scalars(
            select(Refund)
            .where(Refund.status == RefundStatus.pending_approval)
            .order_by(Refund.created_at, Refund.id)
        ).all()
        return ok(refunds=[{**_refund_dict(r), "thread_id": r.thread_id} for r in refunds])


def refund_idempotency_key(thread_id: str, order_id: str) -> str:
    """Same conversation + same order -> same key, every time.

    So if the model (or a network retry) asks for the refund twice, the second call hits
    the UNIQUE key in the DB and returns the first refund instead of creating another.
    """
    key = f"refund:{thread_id}:{order_id.strip().upper()}"
    # The DB column is 128 chars. A very long thread id gets hashed, which is still
    # deterministic (same input -> same hash), so idempotency is kept.
    return key if len(key) <= 128 else "refund:" + hashlib.sha256(key.encode()).hexdigest()


def request_refund(order_id: str, amount: Decimal | str, reason: str, thread_id: str) -> ToolResult:
    """Refund request for a CHAT: the idempotency key is built here, in code, from the thread.

    This is what agents use (through the MCP server since Step 7). The caller never picks
    the key, so a model can't create a second refund by inventing a new key. thread_id is
    filled in by our client code, never by the LLM (see app/mcp_client.py).
    """
    if not isinstance(thread_id, str) or not thread_id.strip():
        return fail("invalid_input", "thread_id: a conversation id is required")
    if not isinstance(order_id, str):
        return fail("invalid_input", "order_id: must be text like ORD-1234")
    result = initiate_refund(
        order_id=order_id,
        amount=amount,
        reason=reason,
        idempotency_key=refund_idempotency_key(thread_id, order_id),
        thread_id=thread_id,
    )
    if result.get("error") == "idempotency_key_conflict":
        # Our key allows one refund request per order per conversation. Say that in words
        # the model can pass on, instead of an internal "key conflict".
        return fail(
            "refund_already_requested",
            f"A refund for {order_id} was already requested in this conversation. "
            "Use get_refund_status to see it.",
        )
    return result
