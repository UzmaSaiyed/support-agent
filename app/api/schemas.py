"""Request/response models of the API.

FastAPI validates every request body against these BEFORE our code runs (bad input -> 422
with a clear error) and uses them to draw the Swagger page at /docs.
"""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

# Letters, digits, - and _ only: the id goes into Redis key names, so no spaces or ":".
# 8+ characters so ids are hard to guess (the browser generates a random UUID).
SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{8,64}$"
SessionId = Annotated[str, Field(pattern=SESSION_ID_PATTERN, examples=["3f1c9a7e-2b4d-4e8a-9c11-0d5e6f7a8b9c"])]
Status = Literal["ok", "waiting_approval", "with_human"]


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Optional: leave it out on the first message and the server creates one.
    session_id: SessionId | None = None
    message: str = Field(min_length=1, max_length=2000, examples=["Where is my order ORD-1004?"])


class ChatResponse(BaseModel):
    session_id: str
    # A turn can produce more than one bot text (e.g. agent reply + "refund submitted").
    replies: list[str]
    # ok = bot answers normally; waiting_approval = a refund waits for staff; with_human =
    # a staff member owns the chat (handoff ticket open).
    status: Status


class TranscriptLine(BaseModel):
    role: Literal["customer", "bot"]
    text: str


class ChatHistory(BaseModel):
    session_id: str
    status: Status
    messages: list[TranscriptLine]


class ApprovalDecisionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approve: bool
    note: str | None = Field(default=None, max_length=500, examples=["Photo of damage received."])


class DecisionOut(BaseModel):
    refund_id: int
    status: str
    customer_notified: bool  # False = no paused chat was found (decision saved in the DB only)
    customer_message: str | None
    message: str


class CloseTicketIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    note: str | None = Field(default=None, max_length=500)


class CloseOut(BaseModel):
    ticket_id: int
    released_chat: bool  # True = the bot answers this conversation again
    message: str
