"""Order agent tests.

Most tests use a FAKE model that replies with a script we write. That tests OUR loop
(run tools, send results back, stop, limits) for free, with the same result every run.
The `llm` tests at the bottom call the real model; they are skipped without an API key.
"""
import json
import os
import re

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agents.lc_tools import ORDER_AGENT_TOOLS
from app.agents.order_agent import FALLBACK_REPLY, MAX_TOOL_ROUNDS, run_order_agent


class ScriptedModel(GenericFakeChatModel):
    """Fake chat model that returns pre-written AIMessages in order.

    GenericFakeChatModel has no bind_tools, so we add one that just records the tools.
    """

    bound_tools: list = []

    def bind_tools(self, tools, **kwargs):
        self.bound_tools = list(tools)
        return self


def tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def run(script: list[AIMessage], question: str = "Where is my order?"):
    model = ScriptedModel(messages=iter(script))
    calls = []
    new = run_order_agent(
        [HumanMessage(question)], model=model, on_tool_call=lambda n, a, r: calls.append((n, a, r))
    )
    return new, calls, model


# ---------- offline: the loop ----------

def test_tool_result_goes_back_to_model(recent_delivered_order):
    oid = recent_delivered_order.id
    new, calls, model = run(
        [tool_call("get_order_status", {"order_id": oid}), AIMessage(content="It was delivered.")]
    )

    # AI tool call -> ToolMessage with REAL data from the DB -> final AI answer.
    assert [type(m) for m in new] == [AIMessage, ToolMessage, AIMessage]
    tool_msg = new[1]
    assert tool_msg.tool_call_id == "call_1"  # result is linked to the call that asked for it
    payload = json.loads(tool_msg.content)
    assert payload["ok"] is True and payload["order_id"] == oid
    assert payload["tracking_number"] == recent_delivered_order.tracking_number
    assert new[-1].text == "It was delivered."
    assert {t.name for t in model.bound_tools} == {t.name for t in ORDER_AGENT_TOOLS}


def test_unknown_order_result_is_an_error_not_a_crash():
    new, calls, _ = run(
        [tool_call("get_order_status", {"order_id": "ORD-9999"}), AIMessage(content="Not found.")]
    )
    assert calls[0][2]["error"] == "order_not_found"
    assert json.loads(new[1].content)["error"] == "order_not_found"


def test_several_tool_calls_in_one_turn(recent_delivered_order, shipped_order):
    both = AIMessage(
        content="",
        tool_calls=[
            {"name": "get_order_status", "args": {"order_id": recent_delivered_order.id}, "id": "a"},
            {"name": "get_order_status", "args": {"order_id": shipped_order.id}, "id": "b"},
        ],
    )
    new, calls, _ = run([both, AIMessage(content="Here are both.")])

    # Every tool call needs its own ToolMessage with the matching id.
    assert [m.tool_call_id for m in new if isinstance(m, ToolMessage)] == ["a", "b"]
    assert len(calls) == 2


def test_hallucinated_tool_name_gets_error_result():
    new, calls, _ = run([tool_call("delete_order", {"order_id": "ORD-1001"}), AIMessage(content="Sorry.")])
    assert calls[0][2]["error"] == "unknown_tool"
    assert new[-1].text == "Sorry."


def test_missing_tool_argument_gets_error_result():
    # LangChain's own argument check raises here; the loop must turn it into a result.
    new, calls, _ = run([tool_call("get_order_status", {}), AIMessage(content="Which order?")])
    assert calls[0][2]["error"] == "bad_tool_call"


def test_refund_tool_is_not_available_to_order_agent():
    # The order agent can only read. Even if the model asks for initiate_refund, nothing runs.
    new, calls, _ = run(
        [
            tool_call("initiate_refund", {"order_id": "ORD-1001", "amount": "100", "reason": "x"}),
            AIMessage(content="I can't do refunds."),
        ]
    )
    assert calls[0][2]["error"] == "unknown_tool"


def test_loop_stops_after_max_rounds():
    # A model that never stops calling tools must not loop forever.
    script = [tool_call("get_order_status", {"order_id": "ORD-9999"}, f"c{i}") for i in range(20)]
    new, calls, _ = run(script)
    assert len(calls) == MAX_TOOL_ROUNDS
    assert new[-1].text == FALLBACK_REPLY


class BrokenModel(ScriptedModel):
    """Fake model that always fails, like a real model returning '503 high demand'."""

    def _generate(self, *args, **kwargs):
        raise RuntimeError("503 UNAVAILABLE: model overloaded")


def test_fallback_model_is_used_when_primary_fails(monkeypatch):
    from app import llm
    from app.config import settings

    fakes = {
        settings.llm_model: BrokenModel(messages=iter([])),
        "backup": ScriptedModel(messages=iter([AIMessage(content="answer from backup")])),
    }
    monkeypatch.setattr(llm, "get_chat_model", lambda name=None: fakes[name or settings.llm_model])
    # settings is a frozen dataclass, so swap in a copy with a fallback configured.
    monkeypatch.setattr(llm, "settings", settings.__class__(**{**vars(settings), "llm_fallback_model": "backup"}))

    new = run_order_agent([HumanMessage("hi")])  # no model passed -> uses app.llm
    assert new[-1].text == "answer from backup"


# ---------- live: the real model (needs GOOGLE_API_KEY or the chosen provider's key) ----------

TRACKING_RE = re.compile(r"\b[A-Z]{2}\d{10}\b")
needs_llm = pytest.mark.skipif(
    not os.getenv("GOOGLE_API_KEY"), reason="no LLM API key; live model test skipped"
)


@pytest.mark.llm
@needs_llm
def test_live_where_is_my_order(shipped_order):
    new = run_order_agent([HumanMessage(f"Where is my order {shipped_order.id}?")])
    answer = new[-1].text

    called = [tc for m in new if isinstance(m, AIMessage) for tc in m.tool_calls]
    assert any(c["name"] == "get_order_status" for c in called), "must look it up, not guess"
    assert shipped_order.tracking_number in answer


@pytest.mark.llm
@needs_llm
def test_live_unknown_order_is_not_made_up():
    new = run_order_agent([HumanMessage("Where is ORD-9999?")])
    answer = new[-1].text

    results = [json.loads(m.content) for m in new if isinstance(m, ToolMessage)]
    assert results and results[0]["error"] == "order_not_found"
    assert not TRACKING_RE.search(answer), f"invented a tracking number: {answer}"
    assert not any(c in answer for c in ("Delhivery", "Blue Dart", "Ekart", "DTDC"))
