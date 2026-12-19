"""Step 8: the HTTP API, tested with FastAPI's TestClient (offline: fake models).

TestClient calls the app in-process (no real server or port). Used as `with TestClient(app)`,
it also runs the lifespan, so every test goes through the REAL startup: Postgres connection
pool + checkpointer (test DB), graph built with tools from the MCP test server, Redis (DB 15).
Only the LLMs are fakes.
"""
import time
import uuid
from dataclasses import replace

import pytest
import redis
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.api import deps
from app.api.main import create_app
from app.api.routes_chat import WAITING_REPLY
from app.api.sessions import SessionStore
from app.config import settings
from app.graph.builder import build_graph
from app.graph.router import RouteDecision
from tests.fakes import fake_general, fake_router, fake_summary, scripted, tool_call

ADMIN = {"X-Admin-Key": "test-admin-key"}  # set in conftest
ORDER = RouteDecision(intent="order", sentiment="calm")
REFUND = RouteDecision(intent="refund", sentiment="calm")
OTHER = RouteDecision(intent="other", sentiment="calm")
ANGRY = RouteDecision(intent="order", sentiment="angry", customer_email="meera.joshi@example.com")


@pytest.fixture
def r() -> redis.Redis:
    client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
    # Safety net (conftest also checks): never flush the dev database.
    assert client.connection_pool.connection_kwargs["db"] != 0
    client.flushdb()  # every test starts with no sessions / counters / locks
    return client


@pytest.fixture
def make_client(r):
    """make_client(router_decisions, *agent_messages, ttl=, limit=) -> started TestClient."""
    clients = []

    def make(decisions=(), *agent_messages, ttl=1800, limit=20, ip_limit=30, sessions=None):
        def factory(checkpointer):
            return build_graph(
                checkpointer,
                router_llm=fake_router(decisions),
                agent_model=scripted(*agent_messages),
                general_llm=fake_general("Happy to help!"),
                summary_llm=fake_summary("Customer is angry about a late order."),
            )

        store = sessions or SessionStore(r, ttl_seconds=ttl, rate_limit_per_minute=limit, ip_rate_limit_per_minute=ip_limit)
        client = TestClient(create_app(factory, store))
        client.__enter__()  # runs the lifespan (startup)
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.__exit__(None, None, None)  # shutdown: closes the DB pool


def thread_of(r, session_id) -> str | None:
    return r.hget(f"session:{session_id}", "thread_id")


def refund_call(order_id, amount="500.00"):
    return tool_call("request_refund", {"order_id": order_id, "amount": amount, "reason": "arrived damaged"})


def start_refund(make_client, order):
    """Customer asks for a valid refund -> chat paused at the approval gate."""
    client = make_client([REFUND], refund_call(order.id))
    resp = client.post("/chat", json={"message": f"Refund {order.id} please, it arrived damaged"})
    assert resp.status_code == 200, resp.text
    return client, resp.json()


# --- chat basics ----------------------------------------------------------------------------


def test_chat_records_cost_metrics_for_the_conversation(make_client, r, shipped_order):
    # Step 10: every web turn adds to the conversation's row in conversation_metrics.
    from app.db.database import SessionLocal
    from app.db.models import ConversationMetrics
    from tests.fakes import with_usage

    client = make_client([ORDER], with_usage(AIMessage("It shipped."), 800, 40, "gemini-3.5-flash-lite"))
    body = client.post("/chat", json={"message": f"Where is {shipped_order.id}?"}).json()
    with SessionLocal() as session:
        row = session.get(ConversationMetrics, thread_of(r, body["session_id"]))
    assert (row.channel, row.turns, row.llm_calls, row.last_intent) == ("web", 1, 1, "order")
    assert row.cost_usd > 0


def test_chat_answers_and_continues_the_same_conversation(make_client, r, shipped_order):
    client = make_client(
        [ORDER, ORDER],
        tool_call("get_order_status", {"order_id": shipped_order.id}),
        AIMessage(f"Your order {shipped_order.id} has shipped."),
        AIMessage("You're welcome!"),
    )
    first = client.post("/chat", json={"message": f"Where is {shipped_order.id}?"})
    assert first.status_code == 200
    body = first.json()
    # No session_id sent -> the server made one (a UUID) and returns it to the browser.
    session_id = body["session_id"]
    uuid.UUID(session_id)
    assert body["status"] == "ok"
    assert body["replies"] == [f"Your order {shipped_order.id} has shipped."]  # tool steps hidden
    thread_id = thread_of(r, session_id)
    assert thread_id.startswith("web-")

    second = client.post("/chat", json={"session_id": session_id, "message": "Thanks"})
    assert second.json()["replies"] == ["You're welcome!"]
    assert thread_of(r, session_id) == thread_id  # same conversation

    history = client.get(f"/chat/{session_id}").json()
    assert [m["role"] for m in history["messages"]] == ["customer", "bot", "customer", "bot"]
    assert history["status"] == "ok"


@pytest.mark.parametrize(
    "payload",
    [
        {"message": ""},  # empty
        {"message": "x" * 2001},  # too long
        {"session_id": "bad id!", "message": "hi"},  # spaces/! could break Redis keys
        {"session_id": "short", "message": "hi"},  # too short to be hard to guess
        {"message": "hi", "thread_id": "someone-elses-thread"},  # unknown field
    ],
)
def test_bad_chat_input_is_rejected_before_our_code(make_client, payload):
    client = make_client([])  # router has no decisions: would fail if it were ever called
    assert client.post("/chat", json=payload).status_code == 422


def test_session_remembers_customer_email(make_client, r):
    decision = RouteDecision(intent="other", sentiment="calm", customer_email="meera.joshi@example.com")
    client = make_client([decision])
    sid = client.post("/chat", json={"message": "hi, I'm meera.joshi@example.com"}).json()["session_id"]
    assert r.hget(f"session:{sid}", "customer_email") == "meera.joshi@example.com"


def test_unknown_session_history_is_404(make_client):
    client = make_client([])
    assert client.get("/chat/does-not-exist-123").status_code == 404


# --- Done when: session expires after the TTL -------------------------------------------------


def test_session_expires_after_ttl_and_next_message_starts_new_conversation(make_client, r):
    client = make_client([OTHER, OTHER], ttl=1)
    sid = "ttl-test-session"
    client.post("/chat", json={"session_id": sid, "message": "hi"})
    old_thread = thread_of(r, sid)
    # PTTL = milliseconds left (TTL rounds down to whole seconds, so it can already say 0).
    assert old_thread and 0 < r.pttl(f"session:{sid}") <= 1000

    time.sleep(1.5)  # Redis deletes the key by itself
    assert thread_of(r, sid) is None
    assert client.get(f"/chat/{sid}").status_code == 404

    resp = client.post("/chat", json={"session_id": sid, "message": "hi again"})
    assert resp.status_code == 200
    new_thread = thread_of(r, sid)
    assert new_thread and new_thread != old_thread  # fresh conversation
    assert len(client.get(f"/chat/{sid}").json()["messages"]) == 2  # only the new turn


def test_each_message_resets_the_ttl(make_client, r):
    client = make_client([OTHER, OTHER], ttl=2)
    sid = "sliding-ttl-session"
    client.post("/chat", json={"session_id": sid, "message": "hi"})
    time.sleep(1.2)
    client.post("/chat", json={"session_id": sid, "message": "still here"})
    time.sleep(1.2)  # 2.4 s since the FIRST message, but only 1.2 s since the last
    assert thread_of(r, sid) is not None


# --- rate limit and lock --------------------------------------------------------------------


def test_rate_limit_returns_429(make_client):
    client = make_client([OTHER] * 3, limit=3)
    sid = "rate-limit-session"
    # The limiter counts per CLOCK minute. If the 4 requests crossed a minute boundary, the
    # counter would reset and the 4th would pass (this flaked once in Step 10). So don't start
    # in the last 10 s of a minute.
    if (wait := 60 - time.time() % 60) < 10:
        time.sleep(wait + 0.1)
    codes = [client.post("/chat", json={"session_id": sid, "message": "hi"}).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]  # 4th refused WITHOUT calling the router (only 3 decisions)


def _not_near_minute_end():
    # Same reason as above: fixed-window counters reset at each clock minute.
    if (wait := 60 - time.time() % 60) < 10:
        time.sleep(wait + 0.1)


def test_ip_rate_limit_counts_all_sessions_of_one_ip(make_client):
    # Step 13: a script that sends NO session_id gets a new session (and a fresh per-session
    # limit) every time. The per-IP limit still stops it.
    client = make_client([OTHER] * 3, limit=20, ip_limit=3)
    _not_near_minute_end()
    codes = [client.post("/chat", json={"message": "hi"}).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]  # 4 different sessions, same IP


def test_ip_rate_limit_is_per_ip(r):
    store = SessionStore(r, ttl_seconds=60, rate_limit_per_minute=20, ip_rate_limit_per_minute=2)
    _not_near_minute_end()
    assert [store.hit_ip_rate_limit("203.0.113.7") for _ in range(3)] == [False, False, True]
    assert store.hit_ip_rate_limit("198.51.100.9") is False  # another visitor is not blocked


def test_second_message_while_first_is_running_gets_409(make_client, r):
    client = make_client([])
    store = client.app.state.sessions
    sid = "busy-session-1"
    lock = store.lock(sid)
    assert lock.acquire()  # pretend a request of this session is still running
    try:
        assert client.post("/chat", json={"session_id": sid, "message": "hello?"}).status_code == 409
    finally:
        lock.release()


# --- refund: waiting_approval -> staff decides -> customer sees it -------------------------------


def test_refund_pauses_then_approval_shows_up_in_chat(make_client, recent_delivered_order):
    client, body = start_refund(make_client, recent_delivered_order)
    sid = body["session_id"]
    assert body["status"] == "waiting_approval"
    assert any("submitted refund request" in text for text in body["replies"])

    # While paused, a new message is NOT run through the graph (the router has no more
    # decisions, so calling it would fail): the customer gets the fixed waiting text.
    more = client.post("/chat", json={"session_id": sid, "message": "any news?"}).json()
    assert more == {"session_id": sid, "replies": [WAITING_REPLY], "status": "waiting_approval"}

    [pending] = client.get("/approvals", headers=ADMIN).json()
    resp = client.post(f"/approvals/{pending['refund_id']}", json={"approve": True}, headers=ADMIN)
    assert resp.status_code == 200
    out = resp.json()
    assert out["status"] == "approved" and out["customer_notified"]
    assert "has been approved" in out["customer_message"]

    # The browser polls GET /chat/{sid} and sees the decision without sending anything.
    history = client.get(f"/chat/{sid}").json()
    assert history["status"] == "ok"
    assert "has been approved" in history["messages"][-1]["text"]
    assert client.get("/approvals", headers=ADMIN).json() == []


def test_reject_then_deciding_again_is_409(make_client, recent_delivered_order):
    client, body = start_refund(make_client, recent_delivered_order)
    [pending] = client.get("/approvals", headers=ADMIN).json()

    resp = client.post(f"/approvals/{pending['refund_id']}", json={"approve": False, "note": "Need a photo."}, headers=ADMIN)
    assert resp.json()["status"] == "rejected"
    last = client.get(f"/chat/{body['session_id']}").json()["messages"][-1]["text"]
    assert "not approved" in last and "Need a photo." in last

    again = client.post(f"/approvals/{pending['refund_id']}", json={"approve": True}, headers=ADMIN)
    assert again.status_code == 409  # a decided refund can't be flipped


def test_unknown_or_invalid_refund_id(make_client):
    client = make_client([])
    assert client.post("/approvals/99999", json={"approve": True}, headers=ADMIN).status_code == 404
    assert client.post("/approvals/0", json={"approve": True}, headers=ADMIN).status_code == 422
    assert client.post("/approvals/1", json={"approve": "yes please"}, headers=ADMIN).status_code == 422


# --- staff auth ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method,path", [("get", "/approvals"), ("post", "/approvals/1"), ("get", "/handoffs"), ("post", "/handoffs/1/close")]
)
@pytest.mark.parametrize("headers", [{}, {"X-Admin-Key": "wrong"}])
def test_staff_endpoints_need_the_admin_key(make_client, method, path, headers):
    client = make_client([])
    resp = client.request(method, path, json={"approve": True}, headers=headers)
    assert resp.status_code == 401


def test_staff_endpoints_are_off_without_a_configured_key(make_client, monkeypatch):
    client = make_client([])
    monkeypatch.setattr(deps, "settings", replace(settings, admin_api_key=None))
    # Fail closed: no key configured must NOT mean "anyone may approve refunds".
    assert client.get("/approvals", headers=ADMIN).status_code == 503
    assert client.get("/approvals").status_code == 503


# --- handoff: with_human -> staff closes -> bot answers again ---------------------------------


def test_angry_customer_goes_to_human_and_closing_releases_chat(make_client):
    client = make_client([ANGRY, ORDER], AIMessage("Hello again, how can I help?"))
    body = client.post("/chat", json={"message": "This is the THIRD time my order is late!!"}).json()
    sid = body["session_id"]
    assert body["status"] == "with_human"

    [ticket] = client.get("/handoffs", headers=ADMIN).json()
    assert ticket["reason"] == "angry" and "late order" in ticket["summary"]

    resp = client.post(f"/handoffs/{ticket['ticket_id']}/close", json={"note": "Called the customer."}, headers=ADMIN)
    assert resp.status_code == 200 and resp.json()["released_chat"]
    assert client.get(f"/chat/{sid}").json()["status"] == "ok"
    assert client.get("/handoffs", headers=ADMIN).json() == []

    after = client.post("/chat", json={"session_id": sid, "message": "hi"}).json()
    assert after["status"] == "ok" and after["replies"] == ["Hello again, how can I help?"]


def test_close_unknown_ticket_is_404_and_body_is_optional(make_client):
    client = make_client([])
    assert client.post("/handoffs/99999/close", headers=ADMIN).status_code == 404


# --- failures are polite 503s, never stack traces --------------------------------------------


def test_graph_crash_returns_polite_503(make_client, monkeypatch):
    client = make_client([])

    def boom(*args, **kwargs):
        raise RuntimeError("database connection lost")

    monkeypatch.setattr(client.app.state.graph, "invoke", boom)
    resp = client.post("/chat", json={"message": "hi"})
    assert resp.status_code == 503
    assert "database" not in resp.text  # internal detail stays in the server log


def test_redis_down_returns_503(make_client):
    # Port 1: nothing listens there, so every Redis call fails fast.
    dead = redis.Redis.from_url("redis://127.0.0.1:1/15", socket_connect_timeout=0.5, decode_responses=True)
    client = make_client([], sessions=SessionStore(dead, ttl_seconds=60, rate_limit_per_minute=20))
    resp = client.post("/chat", json={"message": "hi"})
    assert resp.status_code == 503
    assert "temporarily unavailable" in resp.json()["detail"]


def test_health(make_client):
    assert make_client([]).get("/health").json() == {"ok": True}


# --- CORS (Step 9): only our own frontend may call the API from a browser -------------------

FRONTEND = "http://localhost:5173"  # default CORS_ORIGINS


def preflight(client, path, origin, request_headers="content-type"):
    # What the browser sends BEFORE a JSON POST from another origin: "may I?"
    return client.options(
        path,
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": request_headers,
        },
    )


def test_cors_preflight_allows_the_frontend(make_client):
    client = make_client([])
    resp = preflight(client, "/chat", FRONTEND)
    assert resp.status_code == 200
    assert resp.headers["access-control-allow-origin"] == FRONTEND
    # A normal request from the frontend also carries the header, or the browser hides the reply.
    assert client.get("/health", headers={"Origin": FRONTEND}).headers["access-control-allow-origin"] == FRONTEND


def test_cors_preflight_allows_the_admin_key_header(make_client):
    resp = preflight(make_client([]), "/approvals/1", FRONTEND, request_headers="content-type,x-admin-key")
    assert resp.status_code == 200
    assert "x-admin-key" in resp.headers["access-control-allow-headers"].lower()


def test_cors_blocks_other_origins(make_client):
    client = make_client([])
    resp = preflight(client, "/chat", "http://evil.example")
    assert resp.status_code == 400  # Starlette refuses the preflight
    assert "access-control-allow-origin" not in resp.headers
    assert "access-control-allow-origin" not in client.get("/health", headers={"Origin": "http://evil.example"}).headers
