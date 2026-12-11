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
    # Remembered once the customer mentions it, so they don't have to repeat it.
    customer_email: str | None
    # Used from Step 6 (handoff after 2 failures). Defined now so the state shape is stable.
    failed_attempts: int
    # True once the conversation is handed to a human (placeholder now, real in Step 6).
    needs_human: bool
    # Step 5: the refund waiting at the approval gate (the request_refund result), or None.
    pending_refund: dict | None
