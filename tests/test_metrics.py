"""Step 10: token + cost counting and the "observability never breaks a chat" rule (offline).

Real Langfuse is not called here (conftest switches tracing off). Its wiring is checked with
fakes for our two hooks (_start_trace/_finish_trace); the real trace is checked by hand.
"""
import uuid
from dataclasses import replace
from decimal import Decimal

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langgraph.checkpoint.memory import InMemorySaver

from app import observability
from app.config import settings
from app.db.database import SessionLocal
from app.db.models import ConversationMetrics
from app.graph.builder import build_graph
from app.graph.router import RouteDecision
from app.observability import UsageTracker, observe_turn
from app.pricing import cost_of
from tests.fakes import fake_router, scripted, tool_call, with_usage

ORDER = RouteDecision(intent="order", sentiment="calm")
LITE = "gemini-3.5-flash-lite"


def new_thread() -> str:
    return f"test-{uuid.uuid4().hex}"


def metrics(thread_id: str) -> ConversationMetrics | None:
    with SessionLocal() as session:
        return session.get(ConversationMetrics, thread_id)


def say(graph, thread_id: str, text: str, channel: str = "cli") -> dict:
    with observe_turn(graph, thread_id, channel=channel, trace_input=text) as turn:
        graph.invoke({"messages": [HumanMessage(text)]}, turn.config)
    return graph.get_state(turn.config).values


def result(*messages: AIMessage) -> LLMResult:
    return LLMResult(generations=[[ChatGeneration(message=m)] for m in messages])


# --- pricing ----------------------------------------------------------------------------------


def test_cost_is_exact_decimal():
    # 1000 in x $0.30/M + 200 out x $2.50/M = $0.0003 + $0.0005. With float this kind of sum
    # drifts (0.1 + 0.2 != 0.3); Decimal gives exactly 0.0008.
    assert cost_of(LITE, 1000, 200) == Decimal("0.0008")
    assert cost_of("gemini-3.1-flash-lite", 1_000_000, 1_000_000) == Decimal("1.75")


def test_prices_fit_the_db_column_exactly():
    # cost_usd is Numeric(16, 8): 2-decimal prices / 1M -> at most 8 decimals, so no rounding.
    from app.pricing import MODEL_PRICES

    for prices in MODEL_PRICES.values():
        for price in prices:
            assert price.as_tuple().exponent >= -2, price


def test_cost_with_7_decimals_is_stored_exactly():
    # Live run showed it: 0.0007753 + 0.0011494 must stay 0.0019247 after two saves.
    from app.observability import save_metrics

    thread_id = new_thread()
    for cost in ("0.0007753", "0.0011494"):
        usage = UsageTracker()
        usage.cost_usd = Decimal(cost)
        save_metrics(thread_id, "cli", usage, turns=1)
    assert metrics(thread_id).cost_usd == Decimal("0.0019247")


def test_unknown_model_has_no_price_not_zero():
    # None, not 0: "we don't know" must not look like "free".
    assert cost_of("some-new-model", 100, 100) is None
    assert cost_of(None, 100, 100) is None


# --- UsageTracker -----------------------------------------------------------------------------


def test_tracker_adds_up_calls_and_counts_errors():
    tracker = UsageTracker()
    tracker.on_llm_end(result(with_usage(AIMessage("a"), 1000, 200, LITE)))
    tracker.on_llm_end(result(with_usage(AIMessage("b"), 500, 100, "gemini-3.1-flash-lite")))
    tracker.on_llm_error(RuntimeError("503"))

    assert tracker.llm_calls == 2
    assert tracker.failed_llm_calls == 1
    assert (tracker.input_tokens, tracker.output_tokens) == (1500, 300)
    # 0.0008 + (500 x 0.25 + 100 x 1.50) / 1M = 0.0008 + 0.000275
    assert tracker.cost_usd == Decimal("0.001075")
    assert tracker.unpriced_calls == 0


def test_tracker_counts_tokens_of_unpriced_model_but_not_cost():
    tracker = UsageTracker()
    tracker.on_llm_end(result(with_usage(AIMessage("a"), 10, 5, "mystery-model")))
    assert (tracker.llm_calls, tracker.unpriced_calls, tracker.input_tokens) == (1, 1, 10)
    assert tracker.cost_usd == 0


# --- a real graph run ---------------------------------------------------------------------------


def test_graph_turns_are_saved_and_add_up(recent_delivered_order):
    order_id = recent_delivered_order.id
    model = scripted(
        # Turn 1: the agent calls a tool (LLM call 1), then answers (LLM call 2).
        with_usage(tool_call("get_order_status", {"order_id": order_id}), 1000, 20, LITE),
        with_usage(AIMessage("Delivered!"), 1200, 30, LITE),
        # Turn 2: one answer, from the fallback model (different price).
        with_usage(AIMessage("You're welcome"), 1300, 10, "gemini-3.1-flash-lite"),
    )
    graph = build_graph(InMemorySaver(), fake_router([ORDER, ORDER]), model)
    thread_id = new_thread()

    say(graph, thread_id, f"Where is {order_id}?")
    first = metrics(thread_id)
    assert (first.turns, first.llm_calls, first.input_tokens, first.output_tokens) == (1, 2, 2200, 50)
    assert first.cost_usd == cost_of(LITE, 1000, 20) + cost_of(LITE, 1200, 30)
    assert first.channel == "cli" and first.last_intent == "order"

    say(graph, thread_id, "Thanks", channel="web")
    second = metrics(thread_id)
    assert (second.turns, second.llm_calls, second.input_tokens) == (2, 3, 3500)
    assert second.cost_usd == first.cost_usd + cost_of("gemini-3.1-flash-lite", 1300, 10)
    assert second.channel == "cli"  # where the conversation STARTED; not overwritten


def test_run_without_turn_or_llm_writes_no_row():
    # Like a staff refund decision: the gate replies with a template, no LLM, not a customer turn.
    thread_id = new_thread()
    graph = build_graph(InMemorySaver(), fake_router([]), scripted())
    with observe_turn(graph, thread_id, channel="staff", count_turn=False):
        pass
    assert metrics(thread_id) is None


def test_tokens_are_saved_even_if_the_run_fails():
    # Tokens spent before a crash were still billed by the provider, so they must be counted.
    thread_id = new_thread()
    graph = build_graph(InMemorySaver(), fake_router([]), scripted())
    with pytest.raises(RuntimeError, match="DB down"):
        with observe_turn(graph, thread_id, channel="web") as turn:
            turn.usage.on_llm_end(result(with_usage(AIMessage("x"), 100, 10, LITE)))
            raise RuntimeError("DB down")
    row = metrics(thread_id)
    assert (row.turns, row.llm_calls, row.cost_usd) == (1, 1, cost_of(LITE, 100, 10))


# --- observability must never break a chat ------------------------------------------------------


def test_metrics_db_failure_does_not_break_the_chat(monkeypatch, shipped_order):
    def broken_save(*args, **kwargs):
        raise RuntimeError("metrics table locked")

    monkeypatch.setattr(observability, "save_metrics", broken_save)
    graph = build_graph(InMemorySaver(), fake_router([ORDER]), scripted(AIMessage("It shipped.")))
    state = say(graph, new_thread(), f"Where is {shipped_order.id}?")
    assert state["messages"][-1].text == "It shipped."


def test_langfuse_failure_does_not_break_the_chat(monkeypatch):
    monkeypatch.setattr(observability, "settings", replace(settings, langfuse_enabled=True))

    def langfuse_down(*args, **kwargs):
        raise ConnectionError("cloud.langfuse.com unreachable")

    monkeypatch.setattr(observability, "_start_trace", langfuse_down)
    graph = build_graph(InMemorySaver(), fake_router([ORDER]), scripted(AIMessage("Which order?")))
    thread_id = new_thread()
    state = say(graph, thread_id, "Where is my order?")

    assert state["messages"][-1].text == "Which order?"
    assert metrics(thread_id).turns == 1  # cost tracking still works without Langfuse
    assert metrics(thread_id).last_trace_id is None


def test_trace_id_is_saved_and_intent_reaches_the_trace(monkeypatch):
    """With tracing on: the run gets the Langfuse handler, and at the end the trace learns the
    intent (decided by the router DURING the run) and the trace id is stored with the metrics."""
    monkeypatch.setattr(observability, "settings", replace(settings, langfuse_enabled=True))

    class FakeRoot:
        trace_id = "0123456789abcdef0123456789abcdef"

    class FakeHandler(UsageTracker):  # any callback handler works as a stand-in
        pass

    handler = FakeHandler()
    finished = []
    monkeypatch.setattr(observability, "_start_trace", lambda *a: (FakeRoot(), handler))
    monkeypatch.setattr(observability, "_finish_trace", lambda turn: finished.append(turn.intent))

    graph = build_graph(InMemorySaver(), fake_router([ORDER]), scripted(with_usage(AIMessage("Hi"), 5, 5, LITE)))
    thread_id = new_thread()
    with observe_turn(graph, thread_id, channel="web") as turn:
        assert handler in turn.config["callbacks"]
        graph.invoke({"messages": [HumanMessage("Where is my order?")]}, turn.config)

    assert finished == ["order"]
    assert handler.llm_calls == 1  # the handler really received the run's events
    assert metrics(thread_id).last_trace_id == FakeRoot.trace_id


def test_extra_tags_and_metadata_reach_langfuse(monkeypatch):
    """Step 11: the REAL _start_trace hands channel + extra tags + metadata to Langfuse's
    propagate_attributes (which writes them on every span of the trace). Only the Langfuse
    client and CallbackHandler are faked; no network."""
    import contextlib

    import langfuse
    import langfuse.langchain

    captured = {}

    @contextlib.contextmanager
    def fake_propagate(**kwargs):
        captured.update(kwargs)
        yield

    class FakeClient:
        def start_as_current_observation(self, **kwargs):
            return contextlib.nullcontext(object())

    monkeypatch.setattr(langfuse, "propagate_attributes", fake_propagate)
    monkeypatch.setattr(langfuse.langchain, "CallbackHandler", lambda: None)
    monkeypatch.setattr(observability, "_langfuse", lambda: FakeClient())

    with contextlib.ExitStack() as stack:
        observability._start_trace(stack, "eval-x-1", "eval", "hi", ["run:baseline", "case:x"],
                                   {"eval_run": "baseline", "eval_case": "x"})

    assert captured["session_id"] == "eval-x-1"
    assert captured["tags"] == ["eval", "run:baseline", "case:x"]
    assert captured["metadata"] == {"eval_run": "baseline", "eval_case": "x"}


def test_score_trace_sends_an_idempotent_numeric_score(monkeypatch):
    sent = []

    class FakeClient:
        def create_score(self, **kwargs):
            sent.append(kwargs)

    monkeypatch.setattr(observability, "_langfuse", lambda: FakeClient())
    monkeypatch.setattr(observability, "settings", replace(settings, langfuse_enabled=True))

    assert observability.score_trace("t1", "eval_pass", 0, comment="failed checks: outcome", metadata={"a": "b"})
    assert sent == [{"name": "eval_pass", "value": 0, "trace_id": "t1", "score_id": "eval_pass-t1",
                     "data_type": "NUMERIC", "comment": "failed checks: outcome", "metadata": {"a": "b"}}]


def test_score_trace_never_raises_and_is_off_without_tracing(monkeypatch):
    class DownClient:
        def create_score(self, **kwargs):
            raise ConnectionError("langfuse down")

    monkeypatch.setattr(observability, "_langfuse", lambda: DownClient())
    assert observability.score_trace("t1", "eval_pass", 1) is False  # tracing off (tests): nothing sent
    monkeypatch.setattr(observability, "settings", replace(settings, langfuse_enabled=True))
    assert observability.score_trace("t1", "eval_pass", 1) is False  # down: logged, not raised
