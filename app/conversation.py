"""Read-only helpers about ONE conversation's saved state, shared by chat_cli and the API.

Both front ends need the same answers ("is this chat paused for a refund?", "which bot
texts are new?"). Keeping them in one place means the CLI and the web chat can't drift apart.
"""
from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph

Status = Literal["ok", "waiting_approval", "with_human"]


def config_for(thread_id: str) -> dict:
    # thread_id picks WHICH saved conversation the checkpointer loads and saves.
    return {"configurable": {"thread_id": thread_id}}


def pending_approval(graph: CompiledStateGraph, config: dict) -> dict | None:
    """The approval request this conversation is paused on, or None if it isn't paused."""
    for item in graph.get_state(config).interrupts:
        if isinstance(item.value, dict) and item.value.get("type") == "refund_approval":
            return item.value
    return None


def status_of(graph: CompiledStateGraph, config: dict) -> Status:
    """What the customer should see: bot answering, waiting for a refund decision, or with a human."""
    if pending_approval(graph, config):
        return "waiting_approval"
    if graph.get_state(config).values.get("needs_human"):
        return "with_human"
    return "ok"


def bot_texts(messages: list[BaseMessage]) -> list[str]:
    """The texts a customer should see. Tool calls and tool results are internal, so skipped."""
    return [m.text for m in messages if isinstance(m, AIMessage) and m.text]


def transcript(messages: list[BaseMessage]) -> list[dict]:
    """Customer + bot texts only, as JSON-safe dicts (for the web chat's history)."""
    out = []
    for m in messages:
        if isinstance(m, HumanMessage):
            out.append({"role": "customer", "text": m.text})
        elif isinstance(m, AIMessage) and m.text:
            out.append({"role": "bot", "text": m.text})
    return out
