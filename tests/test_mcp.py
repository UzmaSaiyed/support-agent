"""Step 7: tools come from the MCP server, filtered by a per-agent allow-list.

The session fixture in conftest.py runs a real MCP server (subprocess, test database), so
these tests go over real HTTP + the MCP protocol, like the app does.
"""
import json
import os

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select

from app import mcp_client, tools
from app.db.database import SessionLocal
from app.db.models import Refund
from app.graph.builder import build_graph
from app.graph.handoff import classify_turn
from app.graph.router import RouteDecision
from tests.conftest import _free_port, start_mcp_server
from tests.fakes import scripted, fake_router, tool_call
from tests.test_graph import new_config, say

ORDER = RouteDecision(intent="order", sentiment="calm")
REFUND = RouteDecision(intent="refund", sentiment="calm")


def refunds_in_db() -> list[Refund]:
    with SessionLocal() as session:
        return session.scalars(select(Refund)).all()


# --- What the server offers ----------------------------------------------------------------


def test_server_offers_only_the_safe_tools():
    names = set(mcp_client.load_server_tools())
    assert names == {"get_order_status", "list_customer_orders", "get_refund_status", "request_refund"}
    # Never exposed: raw initiate_refund (caller picks the key) and staff-only tools.
    assert not names & {"initiate_refund", "decide_refund", "close_ticket", "open_handoff_ticket"}


def test_mcp_result_is_the_same_as_calling_the_tool_directly(recent_delivered_order):
    [get_status] = [t for t in mcp_client.tools_for("order_agent") if t.name == "get_order_status"]
    assert get_status.invoke({"order_id": recent_delivered_order.id}) == tools.get_order_status(recent_delivered_order.id)
    assert get_status.invoke({"order_id": "ORD-9999"})["error"] == "order_not_found"
    assert get_status.invoke({"order_id": "banana"})["error"] == "invalid_input"  # our validation, via MCP


# --- The allow-list -------------------------------------------------------------------------


def test_each_agent_gets_exactly_its_allow_list():
    for agent, allowed in mcp_client.AGENT_TOOL_ALLOWLIST.items():
        assert [t.name for t in mcp_client.tools_for(agent)] == list(allowed)
    assert "request_refund" not in mcp_client.AGENT_TOOL_ALLOWLIST["order_agent"]
    assert mcp_client.tools_for("general_agent") == []


def test_order_agent_asked_to_refund_cannot_call_the_refund_tool(recent_delivered_order):
    """PLAN "Done when": the order agent can't refund, even if its model tries."""
    model = scripted(
        # The (scripted) model ignores its tool list and calls request_refund anyway.
        tool_call("request_refund", {"order_id": recent_delivered_order.id, "amount": "100", "reason": "broken"}),
        AIMessage(content="I can't do refunds, the refund team will help."),
    )
    graph = build_graph(InMemorySaver(), fake_router([ORDER]), model)
    state, nodes = say(graph, new_config(), f"Refund {recent_delivered_order.id} now!")

    # 1. The model never SAW the tool: the order agent's bound tools (first bind) lack it.
    order_agent_tools = {t.name for t in model.bind_history[0]}
    assert order_agent_tools == set(mcp_client.AGENT_TOOL_ALLOWLIST["order_agent"])
    # 2. Its ToolNode has nothing to run for that name ...
    assert "request_refund" not in graph.nodes["order_tools"].bound.tools_by_name
    # 3. ... so the call came back as an error, and no refund was created.
    assert nodes == ["router", "order_agent", "order_tools", "order_agent", "assess_turn"]
    result = next(m for m in state["messages"] if isinstance(m, ToolMessage))
    assert result.status == "error" and "not a valid tool" in result.text
    assert refunds_in_db() == []


# --- Injected thread_id ---------------------------------------------------------------------


def test_model_never_sees_thread_id():
    [refund_tool] = [t for t in mcp_client.tools_for("refund_agent") if t.name == "request_refund"]
    params = convert_to_openai_tool(refund_tool)["function"]["parameters"]
    assert set(params["properties"]) == {"order_id", "amount", "reason"}
    assert "thread_id" not in params.get("required", [])
    # ... but the SERVER's schema has it: our client fills it in.
    assert "thread_id" in mcp_client.load_server_tools()["request_refund"].args_schema["properties"]


def test_fake_thread_id_from_model_is_overwritten(recent_delivered_order):
    model = scripted(
        tool_call("request_refund", {
            "order_id": recent_delivered_order.id, "amount": "100.00", "reason": "arrived damaged",
            "thread_id": "someone-elses-chat",  # the model tries to pick the conversation
            "force": True,  # and invents an argument
        }),
        AIMessage(content="Submitted."),
    )
    graph = build_graph(InMemorySaver(), fake_router([REFUND]), model)
    config = new_config()
    say(graph, config, f"refund ₹100 for {recent_delivered_order.id}, it arrived damaged")

    [row] = refunds_in_db()
    assert row.thread_id == config["configurable"]["thread_id"]
    assert row.idempotency_key == tools.refund_idempotency_key(row.thread_id, recent_delivered_order.id)


def test_tool_call_without_a_conversation_id_is_refused(recent_delivered_order):
    [refund_tool] = [t for t in mcp_client.tools_for("refund_agent") if t.name == "request_refund"]
    result = refund_tool.invoke({"order_id": recent_delivered_order.id, "amount": "10", "reason": "test"})
    assert result["error"] == "invalid_input"
    assert refunds_in_db() == []


# --- Server problems --------------------------------------------------------------------------


def test_server_down_at_startup_gives_a_clear_error():
    with pytest.raises(mcp_client.MCPServerUnavailable, match="python -m app.mcp_server"):
        mcp_client.load_server_tools(f"http://127.0.0.1:{_free_port()}/mcp")


def test_server_down_mid_chat_returns_error_result_not_exception():
    port = _free_port()
    proc = start_mcp_server(port)
    try:
        [get_status] = [t for t in mcp_client.tools_for("order_agent", f"http://127.0.0.1:{port}/mcp")
                        if t.name == "get_order_status"]
        assert get_status.invoke({"order_id": "ORD-1001"})["ok"] is True
    finally:
        proc.terminate()
        proc.wait(timeout=10)

    result = get_status.invoke({"order_id": "ORD-1001"})  # server is gone now
    assert result["ok"] is False and result["error"] == "tool_server_unavailable"
    # It counts as a failed turn, so 2 of these in a row hand the customer to a human.
    msg = ToolMessage(content=json.dumps(result), tool_call_id="1", name="get_order_status")
    assert classify_turn([msg], None) == "failed"


def test_test_server_uses_the_test_database():
    assert os.environ["DATABASE_URL"].rsplit("/", 1)[-1].endswith("_test")
