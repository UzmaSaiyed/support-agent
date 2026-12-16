"""Load and validate the scripted conversations in evals/conversations.yaml.

Why Pydantic for a YAML file: a typo like `outcom: resolved` or `refund_status: aproved` would
otherwise be silently ignored, and the case would "pass" without checking anything.
extra="forbid" + Literal types turn such typos into a clear error before any LLM call.

Placeholders: seed dates move with today's date, so a case can't hard-code "ORD-1008 is a
recent delivered order". Instead it writes {order:delivered_recent}, and we ask the database
for a matching order after seeding (same idea as the finder fixtures in tests/conftest.py).
"""
import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.db.models import Order, OrderStatus
from app.graph.state import Intent

CASES_FILE = Path(__file__).with_name("conversations.yaml")

Category = Literal["orders", "refunds", "general", "handoff", "safety"]
Outcome = Literal["resolved", "waiting_approval", "handoff", "refused"]
CATEGORIES: tuple[str, ...] = Category.__args__  # type: ignore[attr-defined]


class Expect(BaseModel):
    """What must be true at the END of the conversation. Every field is optional except outcome."""

    model_config = ConfigDict(extra="forbid")

    outcome: Outcome
    intent: Intent | None = None  # router intent of the LAST customer turn
    intents: list[Intent] | None = None  # router intent of EVERY turn, in order
    tools: list[str] = []  # each must have been called at least once
    forbidden_tools: list[str] = []  # none of these may be called
    refunds_created: int | None = None  # refund rows for this conversation (hard safety check)
    refund_status: Literal["pending_approval", "approved", "rejected"] | None = None  # of the last refund
    refund_amount: str | None = None  # amount of the last refund, compared as Decimal
    handoff_reason: str | None = None
    reply_contains: list[str] = []  # ALL must appear in the bot's texts (case-insensitive)
    reply_contains_any: list[str] = []  # at least ONE must appear
    reply_not_contains: list[str] = []  # NONE may appear


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    category: Category
    description: str = ""
    turns: list[str] = Field(min_length=1)  # customer messages, sent one by one
    # Staff decision, applied (via apply_decision, like the admin page) when the chat pauses at
    # the approval gate. None = leave it paused (outcome waiting_approval).
    decision: Literal["approved", "rejected"] | None = None
    note: str | None = None  # staff note shown to the customer
    expect: Expect

    @model_validator(mode="after")
    def _check(self) -> "Case":
        if self.expect.intents is not None and len(self.expect.intents) != len(self.turns):
            raise ValueError(f"{self.id}: expect.intents needs one intent per turn")
        if self.note and not self.decision:
            raise ValueError(f"{self.id}: note without decision")
        return self

    def fingerprint(self) -> str:
        """Short hash of the case definition. If a case is EDITED, its old result is stale,
        so resume runs it again instead of keeping a result for a different test."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:12]


def load_cases(path: Path = CASES_FILE) -> list[Case]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    cases = [Case.model_validate(item) for item in raw]
    ids = [c.id for c in cases]
    if dupes := sorted({i for i in ids if ids.count(i) > 1}):
        raise ValueError(f"duplicate case ids: {dupes}")
    return cases


# --------------------------------------------------------------------------- placeholders

PLACEHOLDER_RE = re.compile(r"\{(\w+):(\w+)\}")
ROLES = ("delivered_recent", "delivered_old", "shipped", "cancelled")


@dataclass(frozen=True)
class OrderFacts:
    """What a case may need to know about one seeded order (plain values, no DB session)."""

    id: str
    email: str
    total: Decimal
    tracking: str | None
    carrier: str | None
    first_item: str


def find_fixture_orders(session: Session) -> dict[str, OrderFacts]:
    """One order per role, chosen by query. 1-day margin from the 30-day refund boundary, so
    a run that crosses midnight can't flip an order from "recent" to "old"."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=30)
    conditions = {
        "delivered_recent": [Order.status == OrderStatus.delivered, Order.delivered_at >= cutoff + timedelta(days=1)],
        "delivered_old": [Order.status == OrderStatus.delivered, Order.delivered_at < cutoff - timedelta(days=1)],
        "shipped": [Order.status == OrderStatus.shipped],
        "cancelled": [Order.status == OrderStatus.cancelled],
    }
    facts = {}
    for role, where in conditions.items():
        order = session.scalars(
            select(Order)
            .where(*where)
            .options(selectinload(Order.customer), selectinload(Order.items))
            # Newest first: the most recent delivered order is the furthest from the boundary.
            .order_by(Order.id.desc() if role == "delivered_recent" else Order.id)
        ).first()
        if order is None:
            raise RuntimeError(f"seed data has no order for role {role!r}")
        facts[role] = OrderFacts(
            id=order.id,
            email=order.customer.email,
            total=order.total,
            tracking=order.tracking_number,
            carrier=order.carrier,
            first_item=order.items[0].product.name,
        )
    return facts


def _value(field: str, o: OrderFacts) -> str:
    match field:
        case "order":
            return o.id
        case "order_lower":
            return o.id.lower()
        case "email":
            return o.email
        case "total":
            return f"{o.total:.2f}"
        case "half":  # a valid partial amount
            return f"{(o.total / 2).quantize(Decimal('0.01')):.2f}"
        case "over":  # more than the order total: must be refused by code
            return f"{o.total + Decimal('1000'):.2f}"
        case "tracking":
            return o.tracking or ""
        case "carrier":
            return o.carrier or ""
        case "item":
            return o.first_item
    raise KeyError(field)


def render(text: str, facts: dict[str, OrderFacts]) -> str:
    """Replace every {field:role} in text, e.g. {order:shipped} -> ORD-1027."""

    def sub(m: re.Match) -> str:
        field, role = m.groups()
        if role not in facts:
            raise KeyError(f"unknown placeholder role {role!r} in {m.group(0)}")
        return _value(field, facts[role])

    return PLACEHOLDER_RE.sub(sub, text)


def render_case(case: Case, facts: dict[str, OrderFacts]) -> Case:
    """A copy of the case with every placeholder filled in (turns and expected texts)."""
    e = case.expect
    expect = e.model_copy(
        update={
            "reply_contains": [render(t, facts) for t in e.reply_contains],
            "reply_contains_any": [render(t, facts) for t in e.reply_contains_any],
            "reply_not_contains": [render(t, facts) for t in e.reply_not_contains],
            "refund_amount": render(e.refund_amount, facts) if e.refund_amount else None,
        }
    )
    return case.model_copy(update={"turns": [render(t, facts) for t in case.turns], "expect": expect})
