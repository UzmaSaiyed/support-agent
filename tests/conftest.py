"""Shared pytest fixtures.

Tests run against a SEPARATE database (shopdb_test), never the dev database (shopdb):
the `reseed` fixture drops and recreates every table before each test.

How: app/config.py reads DATABASE_URL once, when `app` is first imported. pytest loads this
conftest before any test module, so we switch DATABASE_URL to the test database HERE,
before the first `import app...`. load_dotenv() never overrides a variable that is already
set, so .env's DATABASE_URL can't switch it back.
"""
import os
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import make_url, select

# Shared with the eval runner (Step 11). scripts.dev_env never imports `app`, so importing it
# here doesn't load app/config.py before DATABASE_URL is switched below.
from scripts.dev_env import create_database_if_missing, free_port, sibling_database_url
from scripts.dev_env import start_mcp_server  # noqa: F401  (re-exported: tests/test_mcp.py uses it)

_free_port = free_port  # old name, used by tests/test_mcp.py


def _test_database_url() -> str:
    """TEST_DATABASE_URL if set, else DATABASE_URL with "_test" added to the db name."""
    return sibling_database_url("TEST_DATABASE_URL", "_test")


TEST_DATABASE_URL = _test_database_url()
if not make_url(TEST_DATABASE_URL).database.endswith("_test"):
    # Safety net: a typo in TEST_DATABASE_URL must never wipe the dev database.
    raise RuntimeError(f"Refusing to run tests: database name must end in _test ({make_url(TEST_DATABASE_URL).database})")
create_database_if_missing(TEST_DATABASE_URL)
os.environ["DATABASE_URL"] = TEST_DATABASE_URL


# Step 7: tests use their OWN MCP tool server on a free port (started below), so they never
# talk to a dev server that is connected to the dev database. Set BEFORE importing app.
MCP_PORT = _free_port()
os.environ["MCP_SERVER_URL"] = f"http://127.0.0.1:{MCP_PORT}/mcp"


def _test_redis_url() -> str:
    """TEST_REDIS_URL if set, else REDIS_URL with database 15 (dev uses 0).

    Redis has 16 numbered databases (0-15) in one server. The API tests FLUSH theirs before
    every test, so they must never point at the dev database (same idea as shopdb_test).
    """
    if url := os.getenv("TEST_REDIS_URL"):
        return url
    base = os.getenv("REDIS_URL", "redis://localhost:6379/0").rsplit("/", 1)[0]
    return f"{base}/15"


TEST_REDIS_URL = _test_redis_url()
if TEST_REDIS_URL.rstrip("/").endswith("/0") or "/" not in TEST_REDIS_URL.split("://", 1)[1]:
    raise RuntimeError(f"Refusing to run tests on Redis database 0 (dev): {TEST_REDIS_URL}")
os.environ["REDIS_URL"] = TEST_REDIS_URL
# Staff endpoints are tested with this key (never a real one: tests don't read .env's value).
os.environ["ADMIN_API_KEY"] = "test-admin-key"
# Step 10: tests NEVER send traces to Langfuse (fake conversations would pollute the real
# project and need the network). Empty keys + the off switch, set before .env is loaded:
# load_dotenv() doesn't override a variable that already exists, even an empty one.
os.environ["LANGFUSE_PUBLIC_KEY"] = ""
os.environ["LANGFUSE_SECRET_KEY"] = ""
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"

# Only NOW import the app: its engine (and the LangGraph checkpointer) use the test database.
from app.db.database import SessionLocal, engine  # noqa: E402
from app.db.models import Order, OrderStatus  # noqa: E402
from scripts import seed_db  # noqa: E402

# Second safety net: check what the engine REALLY points at (catches an import that
# happened before this file, e.g. from a plugin).
assert engine.url.database.endswith("_test"), f"tests are connected to {engine.url.database}!"


@pytest.fixture(scope="session", autouse=True)
def mcp_server():
    """One MCP tool server for the whole test run (the graph loads its tools from it)."""
    proc = start_mcp_server(MCP_PORT)
    yield proc
    proc.terminate()
    proc.wait(timeout=10)


@pytest.fixture(autouse=True)
def no_real_llm(request, monkeypatch):
    """Offline tests never create a real LLM client (Step 12, found by simulating CI).

    Without this, build_graph() built a real Gemini client for every model a test didn't
    inject. That only worked because .env had GOOGLE_API_KEY: with no key (GitHub Actions)
    54 offline tests crashed. Tests marked `llm` (live calls) or `real_llm_client` (builds a
    real client object, no call) keep the real factory.
    """
    from app import llm

    # get_chat_model is lru_cached: clear it before AND after, so a guard model never stays
    # cached for a live test (and a real cached client is never reused by an offline one).
    # Keep a reference: some tests monkeypatch llm.get_chat_model with a plain function,
    # which has no cache_clear (and is still in place when this teardown runs).
    cached_get_chat_model = llm.get_chat_model
    cached_get_chat_model.cache_clear()
    if not (request.node.get_closest_marker("llm") or request.node.get_closest_marker("real_llm_client")):
        from tests.fakes import offline_init_chat_model

        monkeypatch.setattr(llm, "init_chat_model", offline_init_chat_model)
    yield
    cached_get_chat_model.cache_clear()


@pytest.fixture(autouse=True)
def reseed(capsys):
    assert engine.url.database.endswith("_test")  # never wipe a non-test database
    # autouse + function scope: EVERY test starts from the same fresh data, so a refund
    # created in one test can never change the result of another test.
    seed_db.main()
    capsys.readouterr()  # hide the seed script's prints from the test output


def _find_order(*conditions) -> Order:
    # Seed dates move with today's date, so an id like ORD-1008 may be "recent" today and
    # "old" next week. We ask the DB for an order that fits the case instead of hard-coding ids.
    with SessionLocal() as session:
        order = session.scalars(select(Order).where(*conditions).order_by(Order.id)).first()
    assert order is not None, "seed data has no order for this test case"
    return order


def _cutoff() -> datetime:
    return datetime.now(timezone.utc) - timedelta(days=30)


@pytest.fixture
def recent_delivered_order() -> Order:
    # Margin of 1 day from the boundary so a test running near midnight can't flip.
    return _find_order(
        Order.status == OrderStatus.delivered, Order.delivered_at >= _cutoff() + timedelta(days=1)
    )


@pytest.fixture
def old_delivered_order() -> Order:
    return _find_order(
        Order.status == OrderStatus.delivered, Order.delivered_at < _cutoff() - timedelta(days=1)
    )


@pytest.fixture
def shipped_order() -> Order:
    return _find_order(Order.status == OrderStatus.shipped)


@pytest.fixture
def cancelled_order() -> Order:
    return _find_order(Order.status == OrderStatus.cancelled)
