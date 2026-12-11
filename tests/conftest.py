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

# Only NOW import the app: its engine (and the LangGraph checkpointer) use the test database.
from app.db.database import SessionLocal, engine  # noqa: E402
from app.db.models import Order, OrderStatus  # noqa: E402
from scripts import seed_db  # noqa: E402

# Second safety net: check what the engine REALLY points at (catches an import that
# happened before this file, e.g. from a plugin).
assert engine.url.database.endswith("_test"), f"tests are connected to {engine.url.database}!"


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
