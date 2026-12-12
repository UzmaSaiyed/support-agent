"""Step 2 tools wrapped as LangChain tools, so a chat model can call them.

Since Step 7 the GRAPH gets its tools from the MCP server instead (app/mcp_server.py +
app/mcp_client.py). These local wrappers stay for the Step 3 hand-written loop
(app/agents/order_agent.py) and its tests.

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
from langgraph.prebuilt import ToolRuntime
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



class RefundRequestArgs(BaseModel):
    # Note what is NOT here: idempotency_key and thread_id. The model can't see or set them.
    order_id: str = Field(description="Order id, format ORD-1234.")
    amount: str = Field(
        description='Amount in INR as a plain number string, e.g. "2499.00". Use the full '
        "remaining refundable amount unless the customer asks for less."
    )
    reason: str = Field(description="The customer's reason for the refund, in a few words.")


# Kept as a name here so older imports keep working; the logic lives in app/tools/refunds.py.
refund_idempotency_key = tools.refund_idempotency_key


def request_refund(order_id: str, amount: str, reason: str, runtime: ToolRuntime) -> dict:
    # `runtime` is filled in by LangGraph's ToolNode, not by the model, and it is left out
    # of the schema the model sees. Even if the model sends a "runtime" argument, ToolNode
    # replaces it with the real one (checked by hand on langgraph 1.3.2).
    thread_id = runtime.config["configurable"]["thread_id"]
    return tools.request_refund(order_id=order_id, amount=amount, reason=reason, thread_id=thread_id)


request_refund_tool = StructuredTool.from_function(
    func=request_refund,
    name="request_refund",
    description=(
        "Submit a refund request for a delivered order. It does NOT pay out money: the request "
        "goes to a human for approval. The system checks the refund policy itself and refuses "
        "ineligible requests with a reason. Call it once you know the order id, amount and reason."
    ),
    args_schema=RefundRequestArgs,
)

# The raw initiate_refund is never given to a model: request_refund wraps it and adds the
# idempotency key and thread id in code.
ORDER_AGENT_TOOLS = [get_order_status_tool, list_customer_orders_tool, get_refund_status_tool]
REFUND_AGENT_TOOLS = [get_order_status_tool, get_refund_status_tool, request_refund_tool]
