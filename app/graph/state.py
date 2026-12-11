"""The graph's shared state: one of these exists per conversation (per thread_id).

Every node receives the whole state and returns ONLY the keys it wants to change.
The checkpointer saves the state after every node, so a restart can continue from it.
"""
from typing import Literal

from langgraph.graph import MessagesState

Intent = Literal["order", "refund", "technical", "complaint", "other"]
Sentiment = Literal["calm", "upset", "angry"]


class SupportState(MessagesState):
    # Inherited from MessagesState:
    #   messages: Annotated[list[AnyMessage], add_messages]
    # `add_messages` is a REDUCER: when a node returns {"messages": [new_msg]}, the new
    # message is APPENDED to the list instead of replacing it. Other keys (below) have no
    # reducer, so a returned value simply overwrites the old one.

    # Set by the router on every customer message. None = the router's models all failed
    # this turn (the customer got a "please try again" reply).
    intent: Intent | None
    sentiment: Sentiment
    # Step 6: the router's answer to "does the customer ask for a person?" (this message).
    wants_human: bool
    # Remembered once the customer mentions it, so they don't have to repeat it.
    customer_email: str | None
    # Step 6: failed turns IN A ROW (a successful turn resets it). 2 -> handoff.
    failed_attempts: int
    # Step 6: why THIS turn failed in a way the messages don't show ("llm_unavailable",
    # "tool_limit"), else None. The router resets it at the start of every turn.
    turn_failure: str | None
    # True while a human owns the conversation (open ticket). The bot steps back until
    # staff close the ticket (scripts.handoffs_cli close), which sets it back to False.
    needs_human: bool
    handoff_ticket_id: int | None
    # Why the chat went to a human (kept for follow-up messages while the ticket is open).
    handoff_reason: str | None
    # Step 5: the refund waiting at the approval gate (the request_refund result), or None.
    pending_refund: dict | None
