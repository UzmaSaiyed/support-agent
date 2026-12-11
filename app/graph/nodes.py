"""Graph nodes. A node = a function (state) -> dict of state updates."""
import json
import logging
from collections.abc import Callable, Sequence
from decimal import Decimal
from typing import Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable, RunnableConfig
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from app import tools

# Same safety limit and reply as the Step 3 loop: max tool rounds per customer message.
from app.agents.order_agent import FALLBACK_REPLY, MAX_TOOL_ROUNDS
from app.agents.general_agent import UNKNOWN_FACT_REPLY, GeneralReply
from app.graph.handoff import handoff_reason
from app.graph.router import RouteDecision, classify, clean_email
from app.graph.state import SupportState

logger = logging.getLogger(__name__)

# Shown when every model (primary + fallback, after retries) failed, e.g. "503 high demand".
LLM_UNAVAILABLE_REPLY = (
    "Sorry, I'm having trouble answering right now because our assistant is very busy. "
    "Please try again in a minute."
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
        try:
            decision: RouteDecision = classify(state["messages"], router_llm)
        except Exception:  # noqa: BLE001
            # All models failed. Catching here (not in the CLI) means: the customer gets a
            # polite reply in EVERY frontend (CLI now, API in Step 8), the turn finishes
            # cleanly, and the conversation isn't left with a crashed step in its checkpoint.
            # The full traceback still goes to the log, so real bugs stay visible.
            logger.exception("Router failed: no model could classify the message")
            return {
                "intent": None,
                "wants_human": False,
                # Counts as a failed turn (Step 6): two outages in a row -> a human takes over.
                "turn_failure": "llm_unavailable",
                "messages": [AIMessage(content=LLM_UNAVAILABLE_REPLY)],
            }
        # turn_failure=None: the router runs first in EVERY turn, so this resets the marker.
        update = {
            "intent": decision.intent,
            "sentiment": decision.sentiment,
            "wants_human": decision.wants_human,
            "turn_failure": None,
        }
        # Only overwrite the stored email when a NEW valid one was given.
        if email := clean_email(decision.customer_email):
            update["customer_email"] = email
        return update

    return router


def route_by_intent(state: SupportState) -> str:
    """Conditional edge: returns the NAME of the next node. Plain Python, no LLM.

    Order of checks:
    1. Router failed -> assess_turn (it apologised already; the outage counts as a failure).
    2. A human already owns this chat -> handoff (adds the message to the open ticket).
    3. A handoff rule fires (angry, asks for a person, complaint, technical) -> handoff.
    4. Otherwise the specialist agent for the intent.
    """
    if state.get("intent") is None:
        return "assess_turn"
    if state.get("needs_human") or handoff_reason(state):
        return "handoff"
    return {"order": "order_agent", "refund": "refund_agent"}.get(state["intent"], "general_agent")


def make_agent_node(system_prompt: str, llm_with_tools: Runnable) -> Callable[[SupportState], dict]:
    """One LLM call of an agent. The graph loops agent -> tools -> agent (Step 3's loop)."""

    def agent(state: SupportState) -> dict:
        if tool_rounds_this_turn(state["messages"]) >= MAX_TOOL_ROUNDS:
            return {"turn_failure": "tool_limit", "messages": [AIMessage(content=FALLBACK_REPLY)]}

        prompt = system_prompt
        if email := state.get("customer_email"):
            # Facts from state go in the system prompt, so the agent can use them
            # without the customer repeating themselves.
            prompt += f"\nKnown customer email (given earlier in this chat): {email}"

        try:
            ai_msg = llm_with_tools.invoke([SystemMessage(prompt), *agent_view(state["messages"])])
        except Exception:  # noqa: BLE001  (same reasoning as in the router)
            logger.exception("Agent failed: no model could answer")
            # No tool calls in this message, so tools_condition ends the turn.
            return {"turn_failure": "llm_unavailable", "messages": [AIMessage(content=LLM_UNAVAILABLE_REPLY)]}
        return {"messages": [ai_msg]}

    return agent


def make_general_node(system_prompt: str, general_llm: Runnable) -> Callable[[SupportState], dict]:
    """Greetings / small talk (Step 6). No tools, so it knows NO store facts.

    The "don't invent store facts" rule is enforced HERE, in code: if the model says the
    answer needs store facts, its text is thrown away and the fixed UNKNOWN_FACT_REPLY is
    sent. So "Yes, we sell gift cards!" can't reach the customer even if the model wrote it.
    """

    def general_agent(state: SupportState) -> dict:
        try:
            answer: GeneralReply = general_llm.invoke(
                [SystemMessage(system_prompt), *agent_view(state["messages"])]
            )
        except Exception:  # noqa: BLE001  (same reasoning as in the router)
            logger.exception("General agent failed: no model could answer")
            return {"turn_failure": "llm_unavailable", "messages": [AIMessage(content=LLM_UNAVAILABLE_REPLY)]}
        text = UNKNOWN_FACT_REPLY if answer.needs_store_facts or not answer.reply.strip() else answer.reply
        return {"messages": [AIMessage(content=text)]}

    return general_agent


# ---------------------------------------------------------------------------------------
# Step 5: refund approval gate (human-in-the-loop)
# ---------------------------------------------------------------------------------------


class ApprovalDecision(BaseModel):
    """What a human sends to resume a paused conversation: Command(resume={...}).

    Passed to interrupt() as response_schema, so LangGraph validates the resume value:
    {"decision": "maybe"} raises a ValidationError and the conversation stays paused.
    """

    decision: Literal["approved", "rejected"]
    note: str | None = Field(default=None, max_length=500)


def _inr(amount: str) -> str:
    return f"₹{Decimal(amount):,.2f}"  # "2499.00" -> "₹2,499.00"


def _new_pending_refund(messages: Sequence[AnyMessage]) -> dict | None:
    """The request_refund result from the tool batch that just ran, if it created a pending refund.

    Only the trailing ToolMessages are checked (the batch that just ran), so an older
    result can never send the conversation to the gate again.
    """
    for msg in reversed(messages):
        if not isinstance(msg, ToolMessage):
            break
        if msg.name != "request_refund":
            continue
        try:
            result = json.loads(msg.content)
        except (json.JSONDecodeError, TypeError):
            continue  # ToolNode's own error text (bad arguments), not our JSON
        if result.get("ok") and result.get("status") == "pending_approval":
            return result
    return None


def after_refund_tools(state: SupportState) -> str:
    """Conditional edge after refund_tools. CODE decides if a human is needed, not the LLM.

    Refused requests (policy) have ok=False, so they never reach a human.
    """
    return "refund_submitted" if _new_pending_refund(state["messages"]) else "refund_agent"


def refund_submitted(state: SupportState) -> dict:
    """Tell the customer the request is pending, and remember it for the gate.

    This is its own node ON PURPOSE. The gate node calls interrupt(), and a node that
    interrupts has its return value thrown away and runs again from the top on resume.
    A message returned here is saved by the checkpointer BEFORE the pause.
    """
    refund = _new_pending_refund(state["messages"])
    text = (
        f"I've submitted refund request #{refund['refund_id']} for {_inr(refund['amount'])} "
        f"on order {refund['order_id']}. A member of our team will review it, and I'll let you "
        "know the decision right here."
    )
    # A refund request was submitted: the bot solved this turn, so the failure streak resets.
    return {"pending_refund": refund, "failed_attempts": 0, "messages": [AIMessage(content=text)]}


def decision_message(refund: dict) -> str:
    """Fixed text from the DB's final status. The LLM never writes this: it could say
    "approved" for a rejected refund."""
    what = f"refund of {_inr(refund['amount'])} for order {refund['order_id']}"
    if refund["status"] == "approved":
        return (
            f"Good news: your {what} has been approved. The money will go back to your "
            "original payment method."
        )
    text = f"I'm sorry, your {what} was not approved."
    if refund.get("decision_note"):
        text += f" Note from our team: {refund['decision_note']}"
    return text + " If you have any questions, just reply here and we'll help."


def approval_gate(state: SupportState, config: RunnableConfig) -> dict:
    """Pause until a human approves or rejects the pending refund.

    First run: interrupt() saves the state and stops the graph; the caller sees the value.
    Resume (Command(resume={...})): THIS FUNCTION RUNS AGAIN FROM THE TOP, and this time
    interrupt() returns the human's decision. So everything before interrupt() must be
    safe to repeat (here it only reads state), and decide_refund is idempotent.
    """
    refund = state["pending_refund"]
    decision: ApprovalDecision = interrupt(
        {
            "type": "refund_approval",
            "refund_id": refund["refund_id"],
            "order_id": refund["order_id"],
            "amount": refund["amount"],
            "reason": refund["reason"],
            "thread_id": config["configurable"]["thread_id"],
        },
        response_schema=ApprovalDecision,
    )

    result = tools.decide_refund(refund["refund_id"], decision.decision, decision.note)
    if not result["ok"] and result["error"] != "refund_already_decided":
        # e.g. database down. Raising keeps the conversation paused, so the decision can be
        # sent again later; telling the customer something we didn't save would be worse.
        raise RuntimeError(f"Could not save refund decision: {result['message']}")

    # Read the final status back from the DB: if someone else already decided differently,
    # the customer is told what is really stored, not what this human clicked.
    final = tools.get_refund(refund["refund_id"])
    if not final["ok"]:
        raise RuntimeError(f"Could not read refund {refund['refund_id']}: {final['message']}")
    return {"pending_refund": None, "messages": [AIMessage(content=decision_message(final))]}
