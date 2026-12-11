"""Pydantic input models for every tool.

Why: the LLM fills tool arguments from free text, so they can be messy ("ord-1004 ",
"PRIYA@Example.com", -500). We clean and check them here, once, before any DB work.
If the input is bad, the tool returns a clear error the LLM can read and fix.
"""
import re
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field

ORDER_ID_RE = re.compile(r"^ORD-\d{4,}$")
# Simple on purpose: we only need to catch obvious garbage. The real check is
# "does a customer with this email exist?", which the tool does against the DB.
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _clean_str(v: object) -> object:
    # Runs BEFORE type checking, so " ord-1004 " becomes "ORD-1004" first.
    return v.strip() if isinstance(v, str) else v


def _check_order_id(v: str) -> str:
    v = v.upper()
    if not ORDER_ID_RE.match(v):
        raise ValueError("order id must look like ORD-1234")
    return v


def _check_email(v: str) -> str:
    v = v.lower()
    if not EMAIL_RE.match(v):
        raise ValueError("not a valid email address")
    return v


# Reusable field types: Annotated attaches the validators to the type itself,
# so every model that uses OrderId gets the same rules.
OrderId = Annotated[str, BeforeValidator(_clean_str), AfterValidator(_check_order_id)]
Email = Annotated[str, BeforeValidator(_clean_str), AfterValidator(_check_email)]
# Decimal, never float. decimal_places=2 rejects 10.005 (paise can't be split).
# le=1_000_000 is a sanity cap; the real limit is the order total, checked in code.
Money = Annotated[Decimal, Field(gt=0, le=Decimal("1000000"), max_digits=9, decimal_places=2)]


class _ToolInput(BaseModel):
    # forbid: an unexpected argument (e.g. the LLM invents "force=True") is an error,
    # not silently ignored.
    model_config = ConfigDict(extra="forbid")


class OrderIdInput(_ToolInput):
    order_id: OrderId


class CustomerEmailInput(_ToolInput):
    email: Email


class RefundInput(_ToolInput):
    order_id: OrderId
    amount: Money
    reason: Annotated[str, BeforeValidator(_clean_str), Field(min_length=3, max_length=500)]
    idempotency_key: Annotated[str, BeforeValidator(_clean_str), Field(min_length=8, max_length=128)]
    # Set by our code (never the LLM) so a human decision can resume the right conversation.
    # The constraint goes on `str` only: `Annotated[str | None, Field(max_length=...)]` would
    # try len(None) and crash.
    thread_id: Annotated[str, Field(max_length=128)] | None = None


class RefundIdInput(_ToolInput):
    refund_id: Annotated[int, Field(gt=0)]


class RefundDecisionInput(_ToolInput):
    """A human's decision on a pending refund (approvals CLI / approval gate)."""

    refund_id: Annotated[int, Field(gt=0)]
    decision: Literal["approved", "rejected"]
    note: Annotated[str, BeforeValidator(_clean_str), Field(max_length=500)] | None = None


# --- Step 6: handoff tickets (graph code and staff only, never an LLM tool) ---

HandoffReasonCode = Literal["asked_for_human", "angry", "complaint", "technical", "repeated_failures"]


class HandoffTicketInput(_ToolInput):
    thread_id: Annotated[str, BeforeValidator(_clean_str), Field(min_length=1, max_length=128)]
    # Optional: many customers never give their email before asking for a human.
    customer_email: Email | None = None
    reason: HandoffReasonCode
    summary: Annotated[str, BeforeValidator(_clean_str), Field(min_length=1, max_length=4000)]


class TicketIdInput(_ToolInput):
    ticket_id: Annotated[int, Field(gt=0)]


class CloseTicketInput(_ToolInput):
    ticket_id: Annotated[int, Field(gt=0)]
    note: Annotated[str, BeforeValidator(_clean_str), Field(max_length=500)] | None = None
