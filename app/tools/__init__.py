"""Tools the agents can call. Plain Python functions; Step 3 wraps them for the LLM.

decide_refund / get_refund / list_pending_refunds and the handoff ticket functions are for
HUMANS and graph code (approvals CLI, approval gate, handoff node, handoffs CLI). They are
never given to an LLM.
"""
from app.tools.handoffs import close_ticket, get_ticket, list_open_tickets, open_handoff_ticket
from app.tools.orders import get_order_status, list_customer_orders
from app.tools.refunds import (
    decide_refund,
    get_refund,
    get_refund_status,
    initiate_refund,
    list_pending_refunds,
    refund_idempotency_key,
    request_refund,
)

__all__ = [
    "get_order_status",
    "list_customer_orders",
    "initiate_refund",
    "request_refund",
    "refund_idempotency_key",
    "get_refund_status",
    "decide_refund",
    "get_refund",
    "list_pending_refunds",
    "open_handoff_ticket",
    "get_ticket",
    "list_open_tickets",
    "close_ticket",
]
