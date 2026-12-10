"""Step 2 tools wrapped as LangChain tools, so a chat model can call them.

A LangChain tool = function + name + description + argument schema. The model never
sees our Python code. It only sees the name, the description, and a JSON schema of
the arguments (run `python -m scripts.chat_cli --show-tools` to see exactly that).
So the description is effectively part of the prompt: it tells the model WHEN to use
the tool.

Why separate "LLM-facing" argument models instead of reusing app/tools/schemas.py?
- These only describe the arguments to the model (types + descriptions).
- The REAL validation still happens inside the Step 2 tools, which turn bad input into
  {"ok": False, "error": "invalid_input"}. If LangChain validated strictly here, bad
  input would raise an exception instead of a friendly result the model can read.
"""
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app import tools


class OrderIdArgs(BaseModel):
    order_id: str = Field(description="Order id, format ORD-1234 (e.g. ORD-1004).")


class EmailArgs(BaseModel):
    email: str = Field(description="The customer's email address.")


get_order_status_tool = StructuredTool.from_function(
    func=tools.get_order_status,
    name="get_order_status",
    description=(
        "Get the live status of one order: status (placed/shipped/delivered/cancelled), "
        "items, total in INR, carrier, tracking number, order date and delivery date. "
        "Use this whenever the customer asks about a specific order."
    ),
    args_schema=OrderIdArgs,
)

list_customer_orders_tool = StructuredTool.from_function(
    func=tools.list_customer_orders,
    name="list_customer_orders",
    description=(
        "List all orders of a customer by email, newest first. Use this when the "
        "customer doesn't know their order id but gives their email."
    ),
    args_schema=EmailArgs,
)

get_refund_status_tool = StructuredTool.from_function(
    func=tools.get_refund_status,
    name="get_refund_status",
    description=(
        "Get the refunds already requested for an order and their status "
        "(pending_approval/approved/rejected). Read-only: it does not create a refund."
    ),
    args_schema=OrderIdArgs,
)

# initiate_refund is deliberately NOT wrapped yet. Its idempotency_key must be built by
# our code (thread_id + order_id, Step 5), never invented by the model. It gets wrapped
# in Step 5 for the refund agent only.

ORDER_AGENT_TOOLS = [get_order_status_tool, list_customer_orders_tool, get_refund_status_tool]
# Refund agent (Step 4, read-only for now). Step 5 adds a wrapped initiate_refund here.
REFUND_AGENT_TOOLS = [get_order_status_tool, get_refund_status_tool]
