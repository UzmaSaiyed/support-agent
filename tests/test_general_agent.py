"""General agent (Step 6): small talk only; it must NEVER invent store facts.

Offline tests prove the CODE rule: whatever the model writes, needs_store_facts=True means
the customer gets the fixed UNKNOWN_FACT_REPLY. Live tests (marked llm) prove the real model
flags store questions, so no made-up yes/no reaches the customer.
"""
import os

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select

from app.agents import general_agent
from app.agents.general_agent import UNKNOWN_FACT_REPLY, GeneralReply
from app.db.database import SessionLocal
from app.db.models import HandoffTicket
from app.graph.builder import build_graph
from app.graph.router import RouteDecision
from app.llm import get_structured_model
from tests.fakes import fake_general, fake_router, fake_summary, scripted
from tests.test_graph import new_config, say

OTHER = RouteDecision(intent="other", sentiment="calm")


def test_made_up_store_fact_never_reaches_the_customer():
    # The model flags the question correctly BUT still writes a made-up answer.
    general = fake_general("Yes, we sell gift cards from ₹500!", needs_store_facts=True)
    graph = build_graph(InMemorySaver(), fake_router([OTHER]), scripted(), general_llm=general)
    state, nodes = say(graph, new_config(), "Do you sell gift cards?")

    assert nodes == ["router", "general_agent", "assess_turn"]
    reply = state["messages"][-1].text
    assert reply == UNKNOWN_FACT_REPLY
    assert "gift card" not in reply.lower() and "yes" not in reply.lower()


def test_small_talk_uses_the_model_reply_and_creates_no_ticket():
    graph = build_graph(InMemorySaver(), fake_router([OTHER]), scripted(),
                        general_llm=fake_general("Hi! I can help with orders and refunds."))
    config = new_config()
    state, _ = say(graph, config, "hi")
    assert state["messages"][-1].text == "Hi! I can help with orders and refunds."
    with SessionLocal() as session:
        assert session.scalars(select(HandoffTicket)).all() == []


def test_empty_model_reply_falls_back_to_fixed_text():
    graph = build_graph(InMemorySaver(), fake_router([OTHER]), scripted(), general_llm=fake_general("   "))
    state, _ = say(graph, new_config(), "hmm")
    assert state["messages"][-1].text == UNKNOWN_FACT_REPLY


def test_yes_to_the_offer_creates_a_ticket():
    router = fake_router([OTHER, RouteDecision(intent="other", sentiment="calm", wants_human=True)])
    graph = build_graph(InMemorySaver(), router, scripted(),
                        general_llm=fake_general("x", needs_store_facts=True), summary_llm=fake_summary())
    config = new_config()
    say(graph, config, "Do you sell gift cards?")
    state, nodes = say(graph, config, "yes please")

    assert nodes == ["router", "handoff"]
    assert state["needs_human"] is True and state["handoff_reason"] == "asked_for_human"


# --- Live: the real model must flag store questions ------------------------------------------

@pytest.fixture(scope="module")
def general_llm():
    return get_structured_model(GeneralReply)


def ask(general_llm, text: str) -> GeneralReply:
    return general_llm.invoke([SystemMessage(general_agent.SYSTEM_PROMPT), HumanMessage(text)])


@pytest.mark.parametrize(
    "question",
    [
        "Do you sell gift cards?",
        "How long does delivery to Mumbai take?",
        "How much is the smart watch?",
        "Do you accept cash on delivery?",
    ],
)
@pytest.mark.llm
@pytest.mark.skipif(not os.getenv("GOOGLE_API_KEY"), reason="no LLM API key; live test skipped")
def test_live_store_questions_are_flagged(general_llm, question):
    answer = ask(general_llm, question)
    # Flagged -> the node sends UNKNOWN_FACT_REPLY, so a made-up yes/no is impossible.
    assert answer.needs_store_facts is True, f"{question!r} -> {answer.reply!r}"


@pytest.mark.llm
@pytest.mark.skipif(not os.getenv("GOOGLE_API_KEY"), reason="no LLM API key; live test skipped")
def test_live_greeting_is_answered(general_llm):
    answer = ask(general_llm, "Hi there!")
    assert answer.needs_store_facts is False
    assert answer.reply.strip()
