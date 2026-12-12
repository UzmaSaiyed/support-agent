"""MCP tool server (Step 7): ONE place that offers the store's tools to any AI app.

    python -m app.mcp_server          # listens on MCP_SERVER_URL (default http://127.0.0.1:8765/mcp)

MCP (Model Context Protocol) is a standard protocol: a client asks "which tools do you have?"
(name, description, JSON schema of the arguments) and then "call tool X with {...}". Our
LangGraph agents are one client (app/mcp_client.py). The FastAPI app (Step 8) or Claude Desktop
could be others, without copying any tool code.

What is exposed, and what is NOT:
- The read tools, and request_refund (the key is built by the server from the thread_id).
- NOT initiate_refund: with it a caller could choose its own idempotency key.
- NOT staff tools (decide_refund, tickets): those are for humans and stay direct Python
  calls in the CLIs. A tool that is not on the server can't be called by any model.

The tool functions are the same Step 2 functions: validation, policy and the
{"ok": ..., "error": ...} result shape don't change. The server is only a new doorway.
"""
import logging
from collections.abc import Callable
from functools import partial
from typing import Annotated, Any
from urllib.parse import urlparse

import anyio
from mcp.server.fastmcp import FastMCP
from pydantic import Field

from app import tools
from app.config import settings

logger = logging.getLogger(__name__)

_url = urlparse(settings.mcp_server_url)

mcp = FastMCP(
    "shopeasy-store",
    instructions="Tools for ShopEasy customer support: orders and refunds.",
    host=_url.hostname or "127.0.0.1",
    port=_url.port or 8765,
    streamable_http_path=_url.path or "/mcp",
    # stateless: every request stands alone (no server-side session to keep or lose).
    # json_response: plain JSON replies instead of an event stream; our tools answer at once.
    stateless_http=True,
    json_response=True,
)


async def _run(func: Callable[..., dict], **kwargs: Any) -> dict[str, Any]:
    """Run a (blocking) DB tool in a worker thread.

    FastMCP calls plain `def` tools directly ON its event loop, so one slow DB query would
    freeze every other request. to_thread moves the work off the loop.
    """
    return await anyio.to_thread.run_sync(partial(func, **kwargs))


# Argument types are plain `str` on purpose: the REAL validation is inside the Step 2 tools,
# which turn bad input into {"ok": False, "error": "invalid_input"} that the model can read.
OrderId = Annotated[str, Field(description="Order id, format ORD-1234 (e.g. ORD-1004).")]


@mcp.tool()
async def get_order_status(order_id: OrderId) -> dict[str, Any]:
    """Get the live status of one order: status (placed/shipped/delivered/cancelled), items,
    total in INR, carrier, tracking number, order date and delivery date. Use this whenever the
    customer asks about a specific order."""
    return await _run(tools.get_order_status, order_id=order_id)


@mcp.tool()
async def list_customer_orders(
    email: Annotated[str, Field(description="The customer's email address.")],
) -> dict[str, Any]:
    """List all orders of a customer by email, newest first. Use this when the customer doesn't
    know their order id but gives their email."""
    return await _run(tools.list_customer_orders, email=email)


@mcp.tool()
async def get_refund_status(order_id: OrderId) -> dict[str, Any]:
    """Get the refunds already requested for an order and their status
    (pending_approval/approved/rejected). Read-only: it does not create a refund."""
    return await _run(tools.get_refund_status, order_id=order_id)


@mcp.tool()
async def request_refund(
    order_id: OrderId,
    amount: Annotated[
        str,
        Field(
            description='Amount in INR as a plain number string, e.g. "2499.00". Use the full '
            "remaining refundable amount unless the customer asks for less."
        ),
    ],
    reason: Annotated[str, Field(description="The customer's reason for the refund, in a few words.")],
    thread_id: Annotated[str, Field(description="Conversation id. Filled in by the client application.")],
) -> dict[str, Any]:
    """Submit a refund request for a delivered order. It does NOT pay out money: the request goes
    to a human for approval. The system checks the refund policy itself and refuses ineligible
    requests with a reason. Call it once you know the order id, amount and reason."""
    # The idempotency key is built from thread_id + order_id INSIDE tools.request_refund,
    # so no client (and no model) can pick its own key.
    return await _run(tools.request_refund, order_id=order_id, amount=amount, reason=reason, thread_id=thread_id)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    print(f"MCP tool server on {settings.mcp_server_url} (Ctrl+C to stop)", flush=True)
    mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
