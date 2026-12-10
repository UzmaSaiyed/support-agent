"""Refund tools. The refund POLICY lives here, in code, not in any prompt.

initiate_refund only creates a refund request (status pending_approval).
It never pays money out: a human approves it later (Step 5).
"""
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.database import SessionLocal
from app.db.models import Order, OrderStatus, Refund, RefundStatus
from app.tools._common import ToolResult, fail, iso, money, ok, safe_tool
from app.tools.schemas import OrderIdInput, RefundInput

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
    order_id: str, amount: Decimal | str, reason: str, idempotency_key: str
) -> ToolResult:
    """Create a refund request (pending human approval) if the order is eligible.

    Policy (checked in code): order exists, is delivered, was delivered within
    30 days, and 0 < amount <= order total - already refunded.
    """
    args = RefundInput(
        order_id=order_id, amount=amount, reason=reason, idempotency_key=idempotency_key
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
