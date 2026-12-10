"""Graph nodes. A node = a function (state) -> dict of state updates."""
from collections.abc import Callable, Sequence

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable

# Same safety limit and reply as the Step 3 loop: max tool rounds per customer message.
from app.agents.order_agent import FALLBACK_REPLY, MAX_TOOL_ROUNDS
from app.graph.router import RouteDecision, classify, clean_email
from app.graph.state import SupportState

HANDOFF_REPLY = (
    "Thanks for your patience. I'm passing your message to a member of our support team, "
    "who will get back to you as soon as possible."
)


def _last_human_index(messages: Sequence[AnyMessage]) -> int:
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return i
    return 0


def agent_view(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """What an agent sees: earlier turns as TEXT only + the current turn in full.

    Earlier turns may contain tool calls made by ANOTHER agent with tools this agent
    doesn't have (e.g. list_customer_orders). Some providers reject that, and it wastes
    tokens. The earlier text answers already summarise what those tools found.
    """
    start = _last_human_index(messages)
    earlier = [
        m
        for m in messages[:start]
        if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and not m.tool_calls and m.text)
    ]
    return [*earlier, *messages[start:]]


def tool_rounds_this_turn(messages: Sequence[AnyMessage]) -> int:
    start = _last_human_index(messages)
    return sum(1 for m in messages[start:] if isinstance(m, AIMessage) and m.tool_calls)


def make_router_node(router_llm: Runnable) -> Callable[[SupportState], dict]:
    def router(state: SupportState) -> dict:
        decision: RouteDecision = classify(state["messages"], router_llm)
        update = {"intent": decision.intent, "sentiment": decision.sentiment}
        # Only overwrite the stored email when a NEW valid one was given.
        if email := clean_email(decision.customer_email):
            update["customer_email"] = email
        return update

    return router


def route_by_intent(state: SupportState) -> str:
    """Conditional edge: returns the NAME of the next node. Plain Python, no LLM."""
    return {"order": "order_agent", "refund": "refund_agent"}.get(state["intent"], "handoff")


def make_agent_node(system_prompt: str, llm_with_tools: Runnable) -> Callable[[SupportState], dict]:
    """One LLM call of an agent. The graph loops agent -> tools -> agent (Step 3's loop)."""

    def agent(state: SupportState) -> dict:
        if tool_rounds_this_turn(state["messages"]) >= MAX_TOOL_ROUNDS:
            return {"messages": [AIMessage(content=FALLBACK_REPLY)]}

        prompt = system_prompt
        if email := state.get("customer_email"):
            # Facts from state go in the system prompt, so the agent can use them
            # without the customer repeating themselves.
            prompt += f"\nKnown customer email (given earlier in this chat): {email}"

        ai_msg = llm_with_tools.invoke([SystemMessage(prompt), *agent_view(state["messages"])])
        return {"messages": [ai_msg]}

    return agent


def handoff_placeholder(state: SupportState) -> dict:
    """Step 4 placeholder. Step 6 replaces it: LLM summary + handoff ticket in the DB."""
    return {"needs_human": True, "messages": [AIMessage(content=HANDOFF_REPLY)]}
