"""Fake models for offline tests (no API key, no cost, same result every run)."""
from collections.abc import Iterable

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.graph.router import RouteDecision


class ScriptedModel(GenericFakeChatModel):
    """Chat model that returns pre-written AIMessages in order, and records its inputs.

    GenericFakeChatModel has no bind_tools, so we add one that records the tools.
    """

    bound_tools: list = []
    calls: list = []  # the message list received by each call (Pydantic copies defaults per instance)

    def bind_tools(self, tools, **kwargs):
        self.bound_tools = list(tools)
        return self

    def _generate(self, messages, *args, **kwargs):
        self.calls.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


class BrokenModel(ScriptedModel):
    """Always fails, like a real model returning '503 high demand'."""

    def _generate(self, *args, **kwargs):
        raise RuntimeError("503 UNAVAILABLE: model overloaded")


def scripted(*messages: AIMessage) -> ScriptedModel:
    return ScriptedModel(messages=iter(messages))


def tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def fake_router(decisions: Iterable[RouteDecision]) -> RunnableLambda:
    """Stands in for the router LLM: returns the given decisions one per call."""
    it = iter(decisions)
    return RunnableLambda(lambda _messages: next(it))
