"""Model outages (e.g. Gemini "503 UNAVAILABLE"): retry, fallback model, polite reply.

These tests use the PRODUCTION wiring: build_graph() without injected models, so the router
and agents get their models from app/llm.py (get_structured_model / get_model_with_tools,
both with fallback). Only get_chat_model is swapped for fakes. The older graph tests inject
models directly and skip that wiring, which is how the Step 3 retry bug went unnoticed.
"""
import logging
import os

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app import llm
from app.config import settings
from app.graph.builder import build_graph
from app.graph.nodes import LLM_UNAVAILABLE_REPLY
from app.graph.router import RouteDecision
from tests.fakes import Overloaded503Model, fake_router, scripted, tool_call
from tests.test_graph import new_config, say


def route_as(intent: str) -> AIMessage:
    # with_structured_output on a chat model = bind the schema as a tool + parse the tool
    # call. So a fake "router reply" is a tool call named after the schema.
    return tool_call("RouteDecision", {"intent": intent, "sentiment": "calm"}, "route_1")


@pytest.fixture
def use_models(monkeypatch):
    """use_models(primary, fallback): app.llm builds the graph's models from these fakes."""

    def install(primary, fallback):
        monkeypatch.setattr(
            llm, "settings", settings.__class__(**{**vars(settings), "llm_model": "primary-model",
                                                   "llm_fallback_model": "fallback-model"})
        )
        models = {"primary-model": primary, "fallback-model": fallback}
        monkeypatch.setattr(llm, "get_chat_model", lambda name=None: models[name or "primary-model"])

    return install


@pytest.mark.real_llm_client
def test_gemini_really_gets_one_retry(monkeypatch):
    """The Step 3 bug: max_retries=1 meant 1 TOTAL attempt (no retry) for google-genai.

    Reads the config LangChain actually hands to the google-genai SDK. Uses a private
    method (_prepare_request); if a LangChain upgrade breaks this test, re-check what
    max_retries means in the new version. No network call is made.
    """
    if settings.llm_provider != "google_genai":
        pytest.skip("checks the Gemini SDK's retry config")
    # The client refuses to be BUILT without a key (CI has none). Building it makes no
    # network call, so a dummy key is safe; a real key from .env is left alone.
    if not os.getenv("GOOGLE_API_KEY"):
        monkeypatch.setenv("GOOGLE_API_KEY", "dummy-key-never-sent")
    llm.get_chat_model.cache_clear()  # build a fresh client with the key above
    request = llm.get_chat_model()._prepare_request([HumanMessage("hi")])
    assert request["config"].http_options.retry_options.attempts == llm.MAX_ATTEMPTS >= 2


def test_503_on_primary_falls_back_for_router_and_agent(use_models, caplog):
    primary = Overloaded503Model(messages=iter([]))
    fallback = scripted(route_as("order"), AIMessage(content="Your order is on its way."))
    use_models(primary, fallback)

    graph = build_graph(InMemorySaver())
    with caplog.at_level(logging.WARNING, logger="app.llm"):
        state, nodes = say(graph, new_config(), "Where is my order?")

    assert nodes == ["router", "order_agent", "assess_turn"]
    assert state["intent"] == "order"
    assert state["messages"][-1].text == "Your order is on its way."
    assert len(primary.calls) == 2  # router tried the primary, then the agent did
    assert len(fallback.calls) == 2
    # Each primary failure is logged with the model name and the 503.
    failures = [r.getMessage() for r in caplog.records if "failed" in r.getMessage()]
    assert len(failures) == 2 and all("primary-model" in f and "503" in f for f in failures)


def test_all_models_down_gives_polite_reply_and_chat_recovers(use_models, caplog):
    use_models(Overloaded503Model(messages=iter([])), Overloaded503Model(messages=iter([])))
    saver, config = InMemorySaver(), new_config()

    with caplog.at_level(logging.WARNING):
        state, nodes = say(build_graph(saver), config, "I want a refund for ORD-1008")

    assert nodes == ["router", "assess_turn"]  # no agent ran; the outage counts as a failed turn
    assert state["failed_attempts"] == 1
    assert state["messages"][-1].text == LLM_UNAVAILABLE_REPLY
    assert "UNAVAILABLE" not in state["messages"][-1].text  # no raw error for the customer
    # Both models' failures are visible in the log (the fallback's isn't hidden anymore).
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "primary-model" in logged and "fallback-model" in logged
    # The turn finished cleanly: no crashed step left in the checkpoint (the old r2 problem).
    snapshot = build_graph(saver).get_state(config)
    assert snapshot.next == () and snapshot.tasks == ()

    # Models are back: the same conversation continues normally.
    use_models(scripted(route_as("order"), AIMessage(content="Here you go.")), scripted())
    state, nodes = say(build_graph(saver), config, "trying again: where is ORD-1008?")
    assert nodes == ["router", "order_agent", "assess_turn"]
    assert state["messages"][-1].text == "Here you go."


def test_agent_models_down_after_routing_gives_polite_reply(use_models):
    use_models(Overloaded503Model(messages=iter([])), Overloaded503Model(messages=iter([])))
    graph = build_graph(InMemorySaver(), router_llm=fake_router([RouteDecision(intent="refund", sentiment="calm")]))

    state, nodes = say(graph, new_config(), "refund ORD-1008 please")

    assert nodes == ["router", "refund_agent", "assess_turn"]  # polite reply has no tool calls
    assert state["failed_attempts"] == 1
    assert state["messages"][-1].text == LLM_UNAVAILABLE_REPLY
