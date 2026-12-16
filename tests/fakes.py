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

    bound_tools: list = []  # tools of the LAST bind_tools call
    bind_history: list = []  # tools of EVERY bind_tools call, in order (order agent first)
    calls: list = []  # the message list received by each call (Pydantic copies defaults per instance)

    def bind_tools(self, tools, **kwargs):
        self.bound_tools = list(tools)
        self.bind_history.append(list(tools))
        return self

    def _generate(self, messages, *args, **kwargs):
        self.calls.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


class BrokenModel(ScriptedModel):
    """Always fails, like a real model returning '503 high demand'."""

    def _generate(self, *args, **kwargs):
        raise RuntimeError("503 UNAVAILABLE: model overloaded")


class Overloaded503Model(ScriptedModel):
    """Fails exactly like Gemini under load: the REAL GoogleAPIError with code 503.

    Same exception class and message the user saw in chat_cli, so the test proves our
    fallback + friendly reply handle the real thing, not just any RuntimeError.
    """

    def _generate(self, messages, *args, **kwargs):
        self.calls.append(list(messages))
        from langchain_google_genai.chat_models import GoogleAPIError

        raise GoogleAPIError(
            code=503,
            response_json={
                "error": {
                    "code": 503,
                    "message": "This model is currently experiencing high demand.",
                    "status": "UNAVAILABLE",
                }
            },
            response=None,
        )


def scripted(*messages: AIMessage) -> ScriptedModel:
    return ScriptedModel(messages=iter(messages))


def tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def with_usage(message: AIMessage, input_tokens: int, output_tokens: int, model: str | None) -> AIMessage:
    """Give a scripted reply the token counts + model name a real Gemini reply carries
    (same fields: usage_metadata and response_metadata["model_name"]), for cost tests."""
    message.usage_metadata = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    if model:
        message.response_metadata = {**message.response_metadata, "model_name": model}
    return message


def fake_router(decisions: Iterable[RouteDecision]) -> RunnableLambda:
    """Stands in for the router LLM: returns the given decisions one per call."""
    it = iter(decisions)
    return RunnableLambda(lambda _messages: next(it))


def fake_general(reply: str, needs_store_facts: bool = False) -> RunnableLambda:
    """Stands in for the general agent's structured-output LLM (always the same answer)."""
    from app.agents.general_agent import GeneralReply

    return RunnableLambda(lambda _messages: GeneralReply(reply=reply, needs_store_facts=needs_store_facts))


def fake_summary(
    problem: str = "Customer needs help.", what_was_tried: str = "Nothing yet.", calls: list | None = None
) -> RunnableLambda:
    """Stands in for the handoff summary LLM. Pass `calls=[]` to record what it received."""
    from app.graph.handoff import TicketSummary

    def run(messages):
        if calls is not None:
            calls.append(messages)
        return TicketSummary(problem=problem, what_was_tried=what_was_tried)

    return RunnableLambda(run)


def broken_runnable(_messages):
    """For RunnableLambda(broken_runnable): fails like a model whose every attempt is down."""
    raise RuntimeError("503 UNAVAILABLE: model overloaded")
