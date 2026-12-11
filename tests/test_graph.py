"""Graph tests with FAKE router + agent models (offline, free, same result every run).

They test OUR wiring: routing, the agent <-> tools loop, state updates, memory between
turns, and saving/loading state in Postgres. The real router LLM is tested in test_router.py.
"""
import json
import uuid

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.graph.builder import build_graph, postgres_checkpointer
from app.graph.nodes import FALLBACK_REPLY, MAX_TOOL_ROUNDS
from app.graph.router import RouteDecision
from tests.fakes import fake_general, fake_router, fake_summary, scripted, tool_call

ORDER = RouteDecision(intent="order", sentiment="calm")
REFUND = RouteDecision(intent="refund", sentiment="calm")


def new_config() -> dict:
    return {"configurable": {"thread_id": f"test-{uuid.uuid4().hex}"}}


def say(graph, config, text):
    """Send one customer message; return (final state values, names of nodes that ran)."""
    nodes = []
    for update in graph.stream({"messages": [HumanMessage(text)]}, config, stream_mode="updates"):
        nodes.extend(update)
    return graph.get_state(config).values, nodes


def test_order_question_goes_to_order_agent_and_uses_real_tool(recent_delivered_order):
    model = scripted(
        tool_call("get_order_status", {"order_id": recent_delivered_order.id}),
        AIMessage(content="Delivered!"),
    )
    graph = build_graph(InMemorySaver(), fake_router([ORDER]), model)
    state, nodes = say(graph, new_config(), f"Where is {recent_delivered_order.id}?")

    # router -> agent asks for tool -> tools run -> agent answers -> assess_turn -> END
    assert nodes == ["router", "order_agent", "order_tools", "order_agent", "assess_turn"]
    assert state["intent"] == "order" and state["sentiment"] == "calm"
    tool_msg = next(m for m in state["messages"] if isinstance(m, ToolMessage))
    assert json.loads(tool_msg.content)["tracking_number"] == recent_delivered_order.tracking_number
    assert state["messages"][-1].text == "Delivered!"


def test_refund_question_goes_to_refund_agent():
    model = scripted(AIMessage(content="Which order is it?"))
    graph = build_graph(InMemorySaver(), fake_router([REFUND]), model)
    _, nodes = say(graph, new_config(), "I want my money back")
    assert nodes == ["router", "refund_agent", "assess_turn"]


def test_refund_agent_gets_request_refund_but_not_raw_initiate_refund():
    # Step 5: the agent can SUBMIT refunds through the wrapper, which adds the
    # idempotency key in code. The raw tool (key chosen by the caller) is never bound.
    model = scripted(AIMessage(content="ok"))
    graph = build_graph(InMemorySaver(), fake_router([REFUND]), model)
    say(graph, new_config(), "refund please")
    names = {t.name for t in model.bound_tools}
    assert "request_refund" in names
    assert "initiate_refund" not in names


def test_technical_and_complaint_go_to_handoff():
    # Step 6: no agent exists for these yet, so a person handles them (ticket + summary).
    for intent in ("technical", "complaint"):
        decision = RouteDecision(intent=intent, sentiment="calm")
        graph = build_graph(InMemorySaver(), fake_router([decision]), scripted(), summary_llm=fake_summary())
        state, nodes = say(graph, new_config(), "The app crashes when I log in")

        assert nodes == ["router", "handoff"], intent
        assert state["needs_human"] is True
        assert state["handoff_reason"] == intent
        assert f"ticket #{state['handoff_ticket_id']}" in state["messages"][-1].text


def test_other_intent_goes_to_general_agent_not_handoff():
    # Step 6: "hi" no longer creates a ticket.
    graph = build_graph(
        InMemorySaver(), fake_router([RouteDecision(intent="other", sentiment="calm")]), scripted(),
        general_llm=fake_general("Hello! How can I help?"),
    )
    state, nodes = say(graph, new_config(), "hi")
    assert nodes == ["router", "general_agent", "assess_turn"]
    assert not state.get("needs_human")
    assert state["messages"][-1].text == "Hello! How can I help?"


def test_memory_between_turns_and_email_is_remembered():
    model = scripted(AIMessage(content="Hi Priya, which order?"), AIMessage(content="Sure."))
    router = fake_router(
        [
            RouteDecision(intent="order", sentiment="calm", customer_email="  Priya.Sharma@Example.com "),
            ORDER,  # second message has no email: the stored one must survive
        ]
    )
    graph = build_graph(InMemorySaver(), router, model)
    config = new_config()
    say(graph, config, "I'm priya.sharma@example.com")
    state, _ = say(graph, config, "what did I order?")

    assert state["customer_email"] == "priya.sharma@example.com"  # cleaned + kept
    second_call = model.calls[1]
    # The agent saw the first turn (memory) ...
    assert any(isinstance(m, HumanMessage) and "priya" in m.text for m in second_call)
    # ... and the known email in its system prompt.
    assert isinstance(second_call[0], SystemMessage)
    assert "priya.sharma@example.com" in second_call[0].text


def test_invalid_email_from_router_is_ignored():
    router = fake_router([RouteDecision(intent="order", sentiment="calm", customer_email="not-an-email")])
    graph = build_graph(InMemorySaver(), router, scripted(AIMessage(content="ok")))
    state, _ = say(graph, new_config(), "hi")
    assert state.get("customer_email") is None


def test_agent_does_not_see_old_tool_calls(recent_delivered_order):
    # Turn 1 uses a tool. In turn 2 the agent should get turn 1 as text only.
    model = scripted(
        tool_call("get_order_status", {"order_id": recent_delivered_order.id}),
        AIMessage(content="It was delivered."),
        AIMessage(content="You're welcome."),
    )
    graph = build_graph(InMemorySaver(), fake_router([ORDER, ORDER]), model)
    config = new_config()
    say(graph, config, "Where is my order?")
    say(graph, config, "thanks")

    turn2_input = model.calls[-1]
    assert not any(isinstance(m, ToolMessage) for m in turn2_input)
    assert not any(isinstance(m, AIMessage) and m.tool_calls for m in turn2_input)
    assert any(isinstance(m, AIMessage) and m.text == "It was delivered." for m in turn2_input)


def test_tool_loop_limit_per_turn():
    script = [tool_call("get_order_status", {"order_id": "ORD-9999"}, f"c{i}") for i in range(20)]
    graph = build_graph(InMemorySaver(), fake_router([ORDER]), scripted(*script))
    state, nodes = say(graph, new_config(), "where?")

    assert nodes.count("order_tools") == MAX_TOOL_ROUNDS
    assert state["messages"][-1].text == FALLBACK_REPLY


def test_conversation_survives_restart_with_postgres_checkpointer():
    """The crash test: save with one checkpointer connection, load with a brand new one."""
    config = new_config()
    thread_id = config["configurable"]["thread_id"]
    try:
        # "Process 1": chat, then the connection is closed (like the script exiting).
        with postgres_checkpointer() as saver:
            graph = build_graph(saver, fake_router([ORDER]), scripted(AIMessage(content="Hello!")))
            say(graph, config, "my order is ORD-1004")

        # "Process 2": new connection + new graph, same thread_id.
        with postgres_checkpointer() as saver:
            model = scripted(AIMessage(content="You asked about ORD-1004."))
            graph = build_graph(saver, fake_router([ORDER]), model)
            saved = graph.get_state(config).values
            assert [m.text for m in saved["messages"]] == ["my order is ORD-1004", "Hello!"]

            say(graph, config, "which order did I ask about?")
            # The agent received the saved turn as context.
            assert any("ORD-1004" in m.text for m in model.calls[0] if isinstance(m, HumanMessage))
    finally:
        with postgres_checkpointer() as saver:
            saver.delete_thread(thread_id)  # don't leave test data behind
