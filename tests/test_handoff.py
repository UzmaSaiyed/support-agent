"""Handoff rules and node (Step 6), offline with fake models.

Covers the PLAN's "Done when": an angry message creates a ticket with a useful summary, and
two failed attempts in a row create a ticket. Plus: what does NOT count as a failure, the
bot stepping back after a handoff, and closing the ticket to hand the chat back.
"""
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select

from app import tools
from app.db.database import SessionLocal
from app.db.models import HandoffTicket
from app.graph.builder import build_graph
from app.graph.handoff import HANDOFF_FAILED_REPLY, classify_turn
from app.graph.router import RouteDecision
from app.handoffs import close_and_release
from tests.fakes import broken_runnable, fake_router, fake_summary, scripted, tool_call
from tests.test_graph import new_config, say

ORDER = RouteDecision(intent="order", sentiment="calm")
REFUND = RouteDecision(intent="refund", sentiment="calm")


def tickets_for(config) -> list[HandoffTicket]:
    with SessionLocal() as session:
        return session.scalars(
            select(HandoffTicket).where(HandoffTicket.thread_id == config["configurable"]["thread_id"])
        ).all()


def not_found_turn(call_id: str) -> list[AIMessage]:
    """One agent turn that fails: looks up an order that doesn't exist, then apologises."""
    return [tool_call("get_order_status", {"order_id": "ORD-9999"}, call_id), AIMessage(content="Not found, sorry.")]


# --- Done when #1: an angry message creates a ticket with a useful summary -----------------


def test_angry_message_creates_ticket_with_summary():
    summary_calls = []
    router = fake_router(
        [RouteDecision(intent="order", sentiment="angry", customer_email="meera.joshi@example.com")]
    )
    graph = build_graph(
        InMemorySaver(), router, scripted(),
        summary_llm=fake_summary("ORD-1027 is late again.", "Nothing yet.", calls=summary_calls),
    )
    config = new_config()
    state, nodes = say(graph, config, "THIRD TIME ASKING!!! WHERE IS ORD-1027??")

    assert nodes == ["router", "handoff"]  # no agent: angry goes straight to a human
    [ticket] = tickets_for(config)
    assert ticket.reason.value == "angry" and ticket.status.value == "open"
    assert ticket.customer_email == "meera.joshi@example.com"
    # Facts added by CODE (not the LLM) + the LLM's text:
    for part in ("Reason: customer is angry", "Customer: meera.joshi@example.com", "Mood: angry",
                 "Orders mentioned: ORD-1027", "Problem: ORD-1027 is late again.",
                 "Last customer message: THIRD TIME ASKING!!! WHERE IS ORD-1027??"):
        assert part in ticket.summary
    assert state["needs_human"] is True and state["handoff_ticket_id"] == ticket.id
    reply = state["messages"][-1].text
    assert reply.startswith("I'm really sorry") and f"ticket #{ticket.id}" in reply
    # The summary LLM got the conversation as data, after its own system prompt.
    assert "Customer: THIRD TIME ASKING" in summary_calls[0][1].content


# --- Done when #2: two failed attempts in a row create a ticket -----------------------------


def test_two_failed_turns_in_a_row_create_ticket():
    summary_calls = []
    model = scripted(*not_found_turn("c1"), *not_found_turn("c2"))
    graph = build_graph(InMemorySaver(), fake_router([ORDER, ORDER]), model,
                        summary_llm=fake_summary(calls=summary_calls))
    config = new_config()

    state, nodes = say(graph, config, "where is ORD-9999?")
    assert nodes[-1] == "assess_turn" and state["failed_attempts"] == 1
    assert tickets_for(config) == []

    state, nodes = say(graph, config, "I said ORD-9999!")
    assert nodes[-2:] == ["assess_turn", "handoff"]
    [ticket] = tickets_for(config)
    assert ticket.reason.value == "repeated_failures"
    assert "Orders mentioned: ORD-9999" in ticket.summary
    assert state["failed_attempts"] == 0  # reset after the handoff
    assert "couldn't sort this out" in state["messages"][-1].text
    # "What was tried" is visible to the summary LLM: tool calls and their errors.
    transcript = summary_calls[0][1].content
    assert "get_order_status" in transcript and "error order_not_found" in transcript


def test_a_successful_turn_resets_the_streak(recent_delivered_order):
    model = scripted(
        *not_found_turn("c1"),
        tool_call("get_order_status", {"order_id": recent_delivered_order.id}, "c2"),
        AIMessage(content="Found it."),
        *not_found_turn("c3"),
    )
    graph = build_graph(InMemorySaver(), fake_router([ORDER] * 3), model, summary_llm=fake_summary())
    config = new_config()
    say(graph, config, "where is ORD-9999?")
    state, _ = say(graph, config, f"sorry, I meant {recent_delivered_order.id}")
    assert state["failed_attempts"] == 0
    state, nodes = say(graph, config, "and ORD-9999?")

    assert state["failed_attempts"] == 1 and "handoff" not in nodes  # fail, ok, fail: not "in a row"
    assert tickets_for(config) == []


def test_question_without_tools_does_not_change_the_streak():
    model = scripted(*not_found_turn("c1"), AIMessage(content="Which order do you mean?"))
    graph = build_graph(InMemorySaver(), fake_router([ORDER, ORDER]), model, summary_llm=fake_summary())
    config = new_config()
    say(graph, config, "where is ORD-9999?")
    state, _ = say(graph, config, "my order")
    assert state["failed_attempts"] == 1  # neutral turn: neither failure nor success


def test_policy_refusals_are_not_failures(old_delivered_order):
    """The system correctly said "no" (outside the 30-day window): not the bot failing."""
    refuse = [
        tool_call("request_refund", {"order_id": old_delivered_order.id, "amount": "100", "reason": "broken"}, c)
        for c in ("c1", "c2")
    ]
    model = scripted(refuse[0], AIMessage(content="Outside the window."), refuse[1], AIMessage(content="Still no."))
    graph = build_graph(InMemorySaver(), fake_router([REFUND, REFUND]), model, summary_llm=fake_summary())
    config = new_config()
    say(graph, config, f"refund {old_delivered_order.id}")
    state, nodes = say(graph, config, "please, refund it anyway")

    assert state["failed_attempts"] == 0 and "handoff" not in nodes
    assert tickets_for(config) == []


def test_tool_round_limit_counts_as_failure():
    assert classify_turn([HumanMessage("x"), AIMessage(content="...")], "tool_limit") == "failed"


def test_bad_tool_arguments_count_as_failure():
    # ToolNode answers a call with missing args with plain error TEXT (not our JSON).
    model = scripted(tool_call("get_order_status", {}, "c1"), AIMessage(content="Hmm."))
    graph = build_graph(InMemorySaver(), fake_router([ORDER]), model)
    state, _ = say(graph, new_config(), "where is my order?")
    assert state["failed_attempts"] == 1


# --- Other triggers --------------------------------------------------------------------


def test_asking_for_a_human_wins_over_the_refund_agent():
    router = fake_router([RouteDecision(intent="refund", sentiment="calm", wants_human=True)])
    model = scripted()  # would raise StopIteration if the refund agent ran
    graph = build_graph(InMemorySaver(), router, model, summary_llm=fake_summary())
    config = new_config()
    state, nodes = say(graph, config, "Refund ORD-1008, and I want to talk to a real person.")

    assert nodes == ["router", "handoff"]
    assert tickets_for(config)[0].reason.value == "asked_for_human"
    assert "Customer: email not given" in tickets_for(config)[0].summary


def test_llm_down_twice_still_creates_ticket_with_code_summary():
    """Router AND summary LLM down: the outage counts as failures, and the ticket is made
    with the code-only summary. A handoff must never be lost because the LLM is down."""
    graph = build_graph(
        InMemorySaver(), RunnableLambda(broken_runnable), scripted(),
        summary_llm=RunnableLambda(broken_runnable),
    )
    config = new_config()
    say(graph, config, "where is ORD-1008?")
    state, nodes = say(graph, config, "hello??")

    assert nodes == ["router", "assess_turn", "handoff"]
    [ticket] = tickets_for(config)
    assert ticket.reason.value == "repeated_failures"
    assert "(Automatic summary unavailable.)" in ticket.summary
    assert "where is ORD-1008?" in ticket.summary and "hello??" in ticket.summary
    assert state["needs_human"] is True


def test_ticket_save_failure_is_honest(monkeypatch):
    monkeypatch.setattr(tools, "open_handoff_ticket",
                        lambda **_: {"ok": False, "error": "database_error", "message": "down"})
    router = fake_router([RouteDecision(intent="complaint", sentiment="calm")])
    graph = build_graph(InMemorySaver(), router, scripted(), summary_llm=fake_summary())
    state, _ = say(graph, new_config(), "Your service is bad.")

    assert state["messages"][-1].text == HANDOFF_FAILED_REPLY  # no false "a human will reply"
    assert not state.get("needs_human")


# --- After the handoff: bot steps back; closing the ticket hands the chat back ---------------


def test_bot_steps_back_until_ticket_is_closed():
    router = fake_router([
        RouteDecision(intent="complaint", sentiment="upset"),
        ORDER,  # calm follow-up while the ticket is open: STILL goes to the human
        ORDER,  # after the ticket is closed: back to the bot
    ])
    model = scripted(AIMessage(content="Hi, how can I help with your order?"))
    graph = build_graph(InMemorySaver(), router, model, summary_llm=fake_summary())
    config = new_config()

    say(graph, config, "Nobody ever answers my emails.")
    [ticket] = tickets_for(config)

    state, nodes = say(graph, config, "Also, where is ORD-1026?")
    assert nodes == ["router", "handoff"]
    assert state["messages"][-1].text.startswith(f"Thanks, I've added your message to ticket #{ticket.id}")
    [updated] = tickets_for(config)  # still ONE ticket, with a refreshed summary
    assert updated.id == ticket.id and "Also, where is ORD-1026?" in updated.summary
    assert updated.reason.value == "complaint"

    outcome = close_and_release(graph, ticket.id, "Replied by email")
    assert outcome.ok and outcome.released_chat
    state, nodes = say(graph, config, "where is ORD-1026?")
    assert nodes == ["router", "order_agent", "assess_turn"]
    assert state["needs_human"] is False and state["handoff_ticket_id"] is None
    assert tickets_for(config)[0].status.value == "closed"


def test_close_ticket_without_saved_chat():
    t = tools.open_handoff_ticket("no-such-thread", "angry", "summary")
    graph = build_graph(InMemorySaver(), fake_router([]), scripted(), summary_llm=fake_summary())
    outcome = close_and_release(graph, t["ticket_id"])
    assert outcome.ok and not outcome.released_chat
    assert tools.get_ticket(t["ticket_id"])["status"] == "closed"


def test_classify_turn_only_looks_at_the_current_turn(recent_delivered_order):
    # An old failure in an EARLIER turn must not make this turn (no tools) a failure.
    model = scripted(*not_found_turn("c1"), AIMessage(content="You're welcome."))
    graph = build_graph(InMemorySaver(), fake_router([ORDER, ORDER]), model)
    config = new_config()
    say(graph, config, "where is ORD-9999?")
    say(graph, config, "thanks")
    messages = graph.get_state(config).values["messages"]
    assert classify_turn(messages, None) == "neutral"
