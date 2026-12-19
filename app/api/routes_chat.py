"""Customer endpoints: send a message, read the conversation.

The endpoints are plain `def` (not `async def`). Our graph, tools and DB calls are
synchronous, and FastAPI runs `def` endpoints in a thread pool, so one slow LLM call doesn't
block other requests. An `async def` endpoint calling sync code would freeze the whole server.
"""
import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Request, status
from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph
from redis.exceptions import LockError

from app.api.deps import get_graph, get_sessions
from app.api.schemas import SESSION_ID_PATTERN, ChatHistory, ChatRequest, ChatResponse
from app.api.sessions import SessionStore
from app.conversation import bot_texts, config_for, pending_approval, status_of, transcript
from app.observability import observe_turn

logger = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])

# Fixed text (not LLM): while paused, the graph is waiting for a staff decision, not for
# customer input, so the message is NOT sent to the graph.
WAITING_REPLY = (
    "Your refund request is waiting for review by our team. You'll see the decision here "
    "as soon as it's made."
)
ERROR_REPLY = "Sorry, something went wrong on our side. Please try again in a moment."


@router.post("/chat", response_model=ChatResponse)
def chat(
    body: ChatRequest,
    request: Request,
    graph: CompiledStateGraph = Depends(get_graph),
    sessions: SessionStore = Depends(get_sessions),
) -> ChatResponse:
    session_id = body.session_id or str(uuid.uuid4())

    # Rate limits FIRST: a spammer must not cost us an LLM call (or even a DB read).
    # Per IP (Step 13): request.client.host is the caller's IP. Behind Caddy, uvicorn's
    # --proxy-headers takes it from X-Forwarded-For (only trusted because nothing but Caddy can
    # reach the api container). Without it, every request would look like it came from Caddy.
    client_ip = request.client.host if request.client else "unknown"
    if sessions.hit_ip_rate_limit(client_ip):
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many messages from your network. Please wait a minute.")
    if sessions.hit_rate_limit(session_id):
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many messages. Please wait a minute.")

    thread_id = sessions.get_or_create(session_id)
    config = config_for(thread_id)

    lock = sessions.lock(session_id)
    if not lock.acquire():
        raise HTTPException(status.HTTP_409_CONFLICT, "Still answering your previous message.")
    try:
        if pending_approval(graph, config):
            return ChatResponse(session_id=session_id, replies=[WAITING_REPLY], status="waiting_approval")

        seen = len(graph.get_state(config).values.get("messages", []))
        try:
            # Step 10: observe_turn traces this run in Langfuse and saves its tokens/cost.
            # turn.config = our config + the callbacks that do that.
            with observe_turn(graph, thread_id, channel="web", trace_input=body.message) as turn:
                # Same as chat_cli: send ONLY the new message; the checkpointer loads the rest.
                state = graph.invoke({"messages": [HumanMessage(body.message)]}, turn.config)
        except Exception:
            # LLM outages are handled INSIDE the graph (polite reply). Getting here means
            # something else broke (DB down, bug). Log the detail; never show it to customers.
            logger.exception("graph failed for thread %s", thread_id)
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, ERROR_REPLY)

        # Remember the email the router picked up, so staff/Step 9 can see who this is.
        sessions.set_email(session_id, state.get("customer_email"))
        return ChatResponse(
            session_id=session_id,
            replies=bot_texts(state["messages"][seen:]),
            status=status_of(graph, config),
        )
    finally:
        try:
            lock.release()
        except LockError:
            pass  # the 120 s safety timeout already freed it; nothing to do


@router.get("/chat/{session_id}", response_model=ChatHistory)
def history(
    # Path() (not Field) for URL parts; same pattern as the body's session_id.
    session_id: Annotated[str, Path(pattern=SESSION_ID_PATTERN)],
    graph: CompiledStateGraph = Depends(get_graph),
    sessions: SessionStore = Depends(get_sessions),
) -> ChatHistory:
    """The conversation so far + its status. The web chat polls this while a refund waits,
    so the customer sees the decision without sending another message."""
    session = sessions.get(session_id)
    if session is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Session not found or expired. Send a message to start a new chat.")
    config = config_for(session["thread_id"])
    messages = graph.get_state(config).values.get("messages", [])
    return ChatHistory(session_id=session_id, status=status_of(graph, config), messages=transcript(messages))
