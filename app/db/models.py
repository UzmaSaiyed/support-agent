"""ORM models for the mock online store.

Rules followed here:
- Money is Numeric(10, 2) in Postgres and Decimal in Python. Never float, because
  float cannot store values like 0.1 exactly and refund maths must be exact.
- Timestamps are timezone-aware (stored as UTC) so "within 30 days" checks are unambiguous.
"""
import enum
from datetime import datetime
from decimal import Decimal

from sqlalchemy import DateTime, Enum, ForeignKey, Index, Numeric, String, Text, func, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base

Money = Numeric(10, 2)


class OrderStatus(str, enum.Enum):
    placed = "placed"
    shipped = "shipped"
    delivered = "delivered"
    cancelled = "cancelled"


class RefundStatus(str, enum.Enum):
    pending_approval = "pending_approval"
    approved = "approved"
    rejected = "rejected"


def _str_enum(enum_cls: type[enum.Enum], name: str) -> Enum:
    # Stored as a plain VARCHAR (easy to read and to migrate) plus a CHECK constraint,
    # so the database itself rejects invalid values like "shipped!!".
    return Enum(
        enum_cls,
        name=name,
        native_enum=False,
        create_constraint=True,
        length=32,
        values_callable=lambda e: [m.value for m in e],
    )


class Customer(Base):
    __tablename__ = "customers"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    # Unique + indexed: Step 2 looks customers up by email.
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    phone: Mapped[str] = mapped_column(String(20))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    orders: Mapped[list["Order"]] = relationship(back_populates="customer")


class Product(Base):
    __tablename__ = "products"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    sku: Mapped[str] = mapped_column(String(50), unique=True)
    price: Mapped[Decimal] = mapped_column(Money)  # INR


class Order(Base):
    __tablename__ = "orders"

    # Human-friendly string id ("ORD-1001") because customers type it in chat.
    id: Mapped[str] = mapped_column(String(20), primary_key=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    status: Mapped[OrderStatus] = mapped_column(_str_enum(OrderStatus, "order_status"))
    total: Mapped[Decimal] = mapped_column(Money)
    # Only set once the order has shipped.
    carrier: Mapped[str | None] = mapped_column(String(50))
    tracking_number: Mapped[str | None] = mapped_column(String(50))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    delivered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    customer: Mapped[Customer] = relationship(back_populates="orders")
    items: Mapped[list["OrderItem"]] = relationship(
        back_populates="order", cascade="all, delete-orphan"
    )
    refunds: Mapped[list["Refund"]] = relationship(back_populates="order")


class OrderItem(Base):
    __tablename__ = "order_items"

    id: Mapped[int] = mapped_column(primary_key=True)
    order_id: Mapped[str] = mapped_column(ForeignKey("orders.id"), index=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id"))
    quantity: Mapped[int]
    # Copy of the price at purchase time, so later price changes don't rewrite old orders.
    unit_price: Mapped[Decimal] = mapped_column(Money)

    order: Mapped[Order] = relationship(back_populates="items")
    product: Mapped[Product] = relationship()


class Refund(Base):
    __tablename__ = "refunds"

    id: Mapped[int] = mapped_column(primary_key=True)
    order_id: Mapped[str] = mapped_column(ForeignKey("orders.id"), index=True)
    amount: Mapped[Decimal] = mapped_column(Money)
    reason: Mapped[str] = mapped_column(Text)
    status: Mapped[RefundStatus] = mapped_column(
        _str_enum(RefundStatus, "refund_status"), default=RefundStatus.pending_approval
    )
    # UNIQUE: the database guarantees one refund per key, even if the agent retries
    # or two requests race. This is the core of idempotency.
    idempotency_key: Mapped[str] = mapped_column(String(128), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    # Which conversation asked for it (Step 5). The approvals CLI uses it to resume that
    # paused conversation. Nullable: refunds created outside a chat (scripts, tests) have none.
    thread_id: Mapped[str | None] = mapped_column(String(128), index=True)
    # Filled in when a human approves/rejects. The note is shown to the customer.
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    decision_note: Mapped[str | None] = mapped_column(Text)

    order: Mapped[Order] = relationship(back_populates="refunds")


class HandoffReason(str, enum.Enum):
    asked_for_human = "asked_for_human"
    angry = "angry"
    complaint = "complaint"
    technical = "technical"
    repeated_failures = "repeated_failures"


class TicketStatus(str, enum.Enum):
    open = "open"
    closed = "closed"


class HandoffTicket(Base):
    """A conversation handed to a human (Step 6). Staff read the summary instead of the whole chat."""

    __tablename__ = "handoff_tickets"
    __table_args__ = (
        # PARTIAL unique index: thread_id must be unique only among OPEN tickets. So one
        # conversation can have many closed tickets over time, but never two open ones,
        # even if two requests race. Same idea as Refund.idempotency_key: the DB guarantees it.
        Index(
            "uq_handoff_one_open_per_thread",
            "thread_id",
            unique=True,
            postgresql_where=text("status = 'open'"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    # The conversation to hand back to the bot when the ticket is closed.
    thread_id: Mapped[str] = mapped_column(String(128), index=True)
    customer_email: Mapped[str | None] = mapped_column(String(255))
    reason: Mapped[HandoffReason] = mapped_column(_str_enum(HandoffReason, "handoff_reason"))
    summary: Mapped[str] = mapped_column(Text)
    status: Mapped[TicketStatus] = mapped_column(
        _str_enum(TicketStatus, "ticket_status"), default=TicketStatus.open
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    # Changes when the customer writes again while the ticket is open (summary refreshed).
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    close_note: Mapped[str | None] = mapped_column(Text)


class ConversationMetrics(Base):
    """Tokens and cost of ONE conversation (Step 10), added to after every graph run.

    One row per thread_id (not one per turn): "average cost per conversation" is then just
    AVG(cost_usd). Counters are only ever INCREASED, with an atomic upsert in
    app/observability.py, so two requests for the same chat can't lose each other's numbers.
    """

    __tablename__ = "conversation_metrics"

    thread_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    # Where the conversation started: web / cli / staff (refund decision resumed a chat).
    channel: Mapped[str] = mapped_column(String(16))
    turns: Mapped[int] = mapped_column(default=0)  # customer messages
    llm_calls: Mapped[int] = mapped_column(default=0)  # successful LLM calls (router, agents, summary)
    failed_llm_calls: Mapped[int] = mapped_column(default=0)  # e.g. 503s that went to the fallback
    # Calls to a model missing from app/pricing.py: their tokens are counted, their cost isn't.
    unpriced_calls: Mapped[int] = mapped_column(default=0)
    input_tokens: Mapped[int] = mapped_column(default=0)
    output_tokens: Mapped[int] = mapped_column(default=0)
    # 8 decimals = EXACT: price (2 decimals) x whole tokens / 1,000,000 has at most 8 decimals.
    # With 6 decimals each turn would be rounded on save and the sum would drift (seen live:
    # 0.0007753 + 0.0011494 was stored as 0.001924 instead of 0.0019247).
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(16, 8), default=Decimal("0"))
    last_intent: Mapped[str | None] = mapped_column(String(32))
    # Langfuse trace of the latest run: paste it in the Langfuse search to open it.
    last_trace_id: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
