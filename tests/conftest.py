"""Shared pytest fixtures.

WARNING: the `reseed` fixture drops and recreates all tables in the database from .env.
That is fine here (local dev DB with fake data), never point tests at real data.
"""
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select

from app.db.database import SessionLocal
from app.db.models import Order, OrderStatus
from scripts import seed_db


@pytest.fixture(autouse=True)
def reseed(capsys):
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
