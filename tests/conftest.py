"""Shared pytest fixtures.

Tests run against a SEPARATE database (shopdb_test), never the dev database (shopdb):
the `reseed` fixture drops and recreates every table before each test.

How: app/config.py reads DATABASE_URL once, when `app` is first imported. pytest loads this
conftest before any test module, so we switch DATABASE_URL to the test database HERE,
before the first `import app...`. load_dotenv() never overrides a variable that is already
set, so .env's DATABASE_URL can't switch it back.
"""
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psycopg
import pytest
from dotenv import load_dotenv
from psycopg import sql
from sqlalchemy import make_url, select


def _test_database_url() -> str:
    """TEST_DATABASE_URL if set, else DATABASE_URL with "_test" added to the db name."""
    load_dotenv()
    if url := os.getenv("TEST_DATABASE_URL"):
        return url
    dev = make_url(os.environ["DATABASE_URL"])
    return dev.set(database=f"{dev.database}_test").render_as_string(hide_password=False)


def _create_database_if_missing(url: str) -> None:
    """CREATE DATABASE shopdb_test once, so `pytest` works without manual setup.

    CREATE DATABASE can't run inside a transaction, so we use a plain psycopg connection
    in autocommit mode, to the server's built-in "postgres" database.
    """
    u = make_url(url)
    admin = u.set(drivername="postgresql", database="postgres").render_as_string(hide_password=False)
    with psycopg.connect(admin, autocommit=True) as conn:
        exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (u.database,)).fetchone()
        if not exists:
            # sql.Identifier quotes the name safely (no string formatting into SQL).
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(u.database)))


TEST_DATABASE_URL = _test_database_url()
if not make_url(TEST_DATABASE_URL).database.endswith("_test"):
    # Safety net: a typo in TEST_DATABASE_URL must never wipe the dev database.
    raise RuntimeError(f"Refusing to run tests: database name must end in _test ({make_url(TEST_DATABASE_URL).database})")
_create_database_if_missing(TEST_DATABASE_URL)
os.environ["DATABASE_URL"] = TEST_DATABASE_URL


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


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


def start_mcp_server(port: int) -> subprocess.Popen:
    """Start `python -m app.mcp_server` on this port and wait until it accepts connections.

    The child inherits os.environ, so it uses the TEST database (DATABASE_URL set above).
    """
    env = {**os.environ, "MCP_SERVER_URL": f"http://127.0.0.1:{port}/mcp"}
    proc = subprocess.Popen(
        [sys.executable, "-m", "app.mcp_server"],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("MCP test server exited during startup (run python -m app.mcp_server to see why)")
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
            return proc
        except OSError:
            time.sleep(0.2)
    proc.kill()
    raise RuntimeError("MCP test server did not start within 30 s")


@pytest.fixture(scope="session", autouse=True)
def mcp_server():
    """One MCP tool server for the whole test run (the graph loads its tools from it)."""
    proc = start_mcp_server(MCP_PORT)
    yield proc
    proc.terminate()
    proc.wait(timeout=10)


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
