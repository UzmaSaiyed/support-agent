"""Tests for the Step 2 tools. Run: pytest -q"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

import pytest
from sqlalchemy import func, select

from app.db.database import SessionLocal
from app.db.models import Refund
from app.tools import refunds as refunds_module
from app.tools import get_order_status, get_refund_status, initiate_refund, list_customer_orders


def refund_count(**filters) -> int:
    with SessionLocal() as session:
        return session.scalar(select(func.count()).select_from(Refund).filter_by(**filters))


# ---------- get_order_status ----------

def test_valid_order(recent_delivered_order):
    result = get_order_status(recent_delivered_order.id)

    assert result["ok"] is True
    assert result["order_id"] == recent_delivered_order.id
    assert result["status"] == "delivered"
    assert result["total"] == f"{recent_delivered_order.total:.2f}"
    assert result["tracking_number"] and result["carrier"]
    assert result["items"], "order should have items"
    # Items must add up to the total (money maths in Decimal, no rounding drift).
    items_sum = sum(Decimal(i["unit_price"]) * i["quantity"] for i in result["items"])
    assert items_sum == recent_delivered_order.total


def test_order_id_is_normalised(recent_delivered_order):
    # Customers type ids sloppily; " ord-1008 " should still work.
    messy = f"  {recent_delivered_order.id.lower()} "
    assert get_order_status(messy)["order_id"] == recent_delivered_order.id


def test_unknown_order():
    result = get_order_status("ORD-9999")
    assert result == {"ok": False, "error": "order_not_found", "message": result["message"]}
    assert "ORD-9999" in result["message"]


@pytest.mark.parametrize("bad_id", ["1004", "ORD-abc", "", "ORD-1004; DROP TABLE orders", None])
def test_bad_order_id_format(bad_id):
    result = get_order_status(bad_id)
    assert result["ok"] is False
    assert result["error"] == "invalid_input"


# ---------- list_customer_orders ----------

def test_list_customer_orders():
    result = list_customer_orders("  Priya.Sharma@Example.com ")  # case/space-insensitive
    assert result["ok"] is True
    assert result["customer_name"] == "Priya Sharma"
    dates = [o["created_at"] for o in result["orders"]]
    assert dates == sorted(dates, reverse=True), "newest first"


def test_list_orders_unknown_customer():
    result = list_customer_orders("nobody@example.com")
    assert result["ok"] is False and result["error"] == "customer_not_found"


def test_list_orders_bad_email():
    result = list_customer_orders("not-an-email")
    assert result["ok"] is False and result["error"] == "invalid_input"


# ---------- initiate_refund ----------

def test_refund_happy_path(recent_delivered_order):
    result = initiate_refund(recent_delivered_order.id, "100.50", "Item arrived damaged", "key-happy-1")

    assert result["ok"] is True
    assert result["status"] == "pending_approval"  # created, NOT paid out
    assert result["amount"] == "100.50"
    assert result["duplicate"] is False
    with SessionLocal() as session:
        row = session.get(Refund, result["refund_id"])
        assert row.amount == Decimal("100.50")  # exact Decimal, no float drift


def test_refund_full_amount_is_allowed(recent_delivered_order):
    # Boundary: exactly the order total is fine.
    result = initiate_refund(recent_delivered_order.id, recent_delivered_order.total, "Wrong item", "key-full-1")
    assert result["ok"] is True


@pytest.mark.parametrize("order_fixture", ["shipped_order", "cancelled_order"])
def test_refund_on_non_delivered_order(order_fixture, request):
    order = request.getfixturevalue(order_fixture)
    result = initiate_refund(order.id, "10.00", "Changed my mind", f"key-nd-{order.id}")

    assert result["ok"] is False
    assert result["error"] == "order_not_delivered"
    assert refund_count() == 0


def test_refund_over_the_limit(recent_delivered_order):
    too_much = recent_delivered_order.total + Decimal("0.01")
    result = initiate_refund(recent_delivered_order.id, too_much, "Damaged", "key-over-1")

    assert result["ok"] is False
    assert result["error"] == "amount_exceeds_refundable"
    assert refund_count() == 0


def test_partial_refunds_cannot_exceed_total(recent_delivered_order):
    # Two refunds of 60% each: the first is fine, the second would exceed the total.
    part = (recent_delivered_order.total * Decimal("0.6")).quantize(Decimal("0.01"))
    first = initiate_refund(recent_delivered_order.id, part, "Damaged", "key-part-1")
    second = initiate_refund(recent_delivered_order.id, part, "Damaged again", "key-part-2")

    assert first["ok"] is True
    assert second["ok"] is False and second["error"] == "amount_exceeds_refundable"
    remaining = recent_delivered_order.total - part
    assert f"{remaining:.2f}" in second["message"]  # tells the LLM what IS possible


def test_refund_after_30_days(old_delivered_order):
    result = initiate_refund(old_delivered_order.id, "10.00", "Stopped working", "key-old-1")
    assert result["ok"] is False
    assert result["error"] == "refund_window_expired"
    assert refund_count() == 0


def test_refund_unknown_order():
    result = initiate_refund("ORD-9999", "10.00", "Damaged", "key-unknown-1")
    assert result["ok"] is False and result["error"] == "order_not_found"


@pytest.mark.parametrize("bad_amount", ["0", "-50", "10.005", "abc", None])
def test_refund_bad_amount(recent_delivered_order, bad_amount):
    result = initiate_refund(recent_delivered_order.id, bad_amount, "Damaged", "key-bad-amt")
    assert result["ok"] is False
    assert result["error"] == "invalid_input"


def test_duplicate_idempotency_key_creates_one_row(recent_delivered_order):
    # Simulates the agent retrying the same tool call (e.g. after a timeout).
    first = initiate_refund(recent_delivered_order.id, "200.00", "Damaged", "key-dup-1")
    second = initiate_refund(recent_delivered_order.id, "200.00", "Damaged", "key-dup-1")

    assert first["ok"] and second["ok"]
    assert second["refund_id"] == first["refund_id"]
    assert second["duplicate"] is True
    assert refund_count(idempotency_key="key-dup-1") == 1
    assert refund_count() == 1


def test_duplicate_key_works_even_when_amount_is_used_up(recent_delivered_order):
    # Retry of a FULL refund: policy would now say "nothing left", but because the
    # idempotency check runs first, the retry returns the original refund.
    total = recent_delivered_order.total
    first = initiate_refund(recent_delivered_order.id, total, "Damaged", "key-dup-full")
    retry = initiate_refund(recent_delivered_order.id, total, "Damaged", "key-dup-full")

    assert retry["ok"] is True and retry["refund_id"] == first["refund_id"]
    assert refund_count() == 1


def test_same_key_different_request_is_rejected(recent_delivered_order):
    initiate_refund(recent_delivered_order.id, "100.00", "Damaged", "key-conflict")
    result = initiate_refund(recent_delivered_order.id, "150.00", "Damaged", "key-conflict")

    assert result["ok"] is False and result["error"] == "idempotency_key_conflict"
    assert refund_count() == 1


# ---------- concurrency: requests arriving at the same moment ----------

def _run_in_parallel(calls):
    # A Barrier makes all threads start the tool call at the same instant,
    # which is the situation where "check, then insert" code usually breaks.
    barrier = threading.Barrier(len(calls))

    def run(call):
        barrier.wait()
        return call()

    with ThreadPoolExecutor(max_workers=len(calls)) as pool:
        return list(pool.map(run, calls))


def test_parallel_same_key_creates_one_row(recent_delivered_order):
    # Every thread passes the "key exists?" check before any has committed. The UNIQUE
    # constraint lets only one insert win; the rest catch IntegrityError and return it.
    oid = recent_delivered_order.id
    results = _run_in_parallel(
        [lambda: initiate_refund(oid, "100.00", "Damaged", "key-race")] * 5
    )

    assert all(r["ok"] for r in results)
    assert len({r["refund_id"] for r in results}) == 1
    assert refund_count() == 1


def test_parallel_different_keys_cannot_over_refund(recent_delivered_order, monkeypatch):
    # Five different requests, each for the FULL total. Without the row lock, several
    # could read "full amount left" and all succeed. With it, exactly one wins.
    #
    # The race window ("read remaining" -> "insert refund") is only milliseconds, so the
    # threads rarely overlap by luck. We widen it with a small sleep, so this test FAILS
    # reliably if someone removes .with_for_update() (verified by hand).
    original = refunds_module._already_refunded

    def slow_already_refunded(session, order_id):
        value = original(session, order_id)
        time.sleep(0.2)
        return value

    monkeypatch.setattr(refunds_module, "_already_refunded", slow_already_refunded)
    oid, total = recent_delivered_order.id, recent_delivered_order.total
    results = _run_in_parallel(
        [lambda i=i: initiate_refund(oid, total, "Damaged", f"key-race-{i}") for i in range(5)]
    )

    assert sum(r["ok"] for r in results) == 1
    assert all(r["error"] == "amount_exceeds_refundable" for r in results if not r["ok"])
    assert refund_count() == 1


# ---------- get_refund_status ----------

def test_refund_status_before_and_after(recent_delivered_order):
    before = get_refund_status(recent_delivered_order.id)
    assert before["ok"] is True
    assert before["refunds"] == []
    assert before["remaining_refundable"] == f"{recent_delivered_order.total:.2f}"

    initiate_refund(recent_delivered_order.id, "100.00", "Damaged", "key-status-1")
    after = get_refund_status(recent_delivered_order.id)

    assert len(after["refunds"]) == 1
    assert after["refunds"][0]["status"] == "pending_approval"
    assert after["total_refunded"] == "100.00"
    assert after["remaining_refundable"] == f"{recent_delivered_order.total - Decimal('100'):.2f}"


def test_refund_status_unknown_order():
    result = get_refund_status("ORD-9999")
    assert result["ok"] is False and result["error"] == "order_not_found"


# --- Step 5: thread_id + human decisions -------------------------------------------------

from app.tools import decide_refund, get_refund, list_pending_refunds  # noqa: E402


def _pending(order, amount="100.00", key="step5-key-1", thread_id="thread-abc"):
    result = initiate_refund(order.id, amount, "damaged item", key, thread_id=thread_id)
    assert result["ok"], result
    return result["refund_id"]


def test_initiate_refund_stores_thread_id(recent_delivered_order):
    refund_id = _pending(recent_delivered_order)
    assert get_refund(refund_id)["thread_id"] == "thread-abc"
    pending = list_pending_refunds()["refunds"]
    assert [r["refund_id"] for r in pending] == [refund_id]


def test_decide_refund_approve(recent_delivered_order):
    refund_id = _pending(recent_delivered_order)
    result = decide_refund(refund_id, "approved")
    assert result["ok"] and result["status"] == "approved" and result["already_decided"] is False
    assert result["decided_at"] is not None
    assert list_pending_refunds()["refunds"] == []


def test_decide_refund_twice_same_way_is_idempotent(recent_delivered_order):
    # The approval gate node can run again after a crash; a repeat must change nothing.
    refund_id = _pending(recent_delivered_order)
    first = decide_refund(refund_id, "rejected", "no photos")
    second = decide_refund(refund_id, "rejected", "no photos")
    assert second["ok"] and second["already_decided"] is True
    assert second["decided_at"] == first["decided_at"]


def test_decide_refund_cannot_flip_a_decision(recent_delivered_order):
    refund_id = _pending(recent_delivered_order)
    decide_refund(refund_id, "approved")
    result = decide_refund(refund_id, "rejected")
    assert result == {**result, "ok": False, "error": "refund_already_decided"}
    assert get_refund(refund_id)["status"] == "approved"


def test_decide_refund_unknown_id():
    assert decide_refund(999999, "approved")["error"] == "refund_not_found"


@pytest.mark.parametrize("decision", ["maybe", "APPROVE", "", "pending_approval"])
def test_decide_refund_bad_decision(recent_delivered_order, decision):
    refund_id = _pending(recent_delivered_order)
    assert decide_refund(refund_id, decision)["error"] == "invalid_input"
    assert get_refund(refund_id)["status"] == "pending_approval"


def test_rejected_refund_frees_the_amount(recent_delivered_order):
    # Pending refunds count toward the limit; after a rejection the amount is free again.
    total = str(recent_delivered_order.total)
    refund_id = _pending(recent_delivered_order, amount=total, key="step5-full-1")
    assert initiate_refund(recent_delivered_order.id, total, "again", "step5-full-2")["ok"] is False
    decide_refund(refund_id, "rejected")
    assert initiate_refund(recent_delivered_order.id, total, "again", "step5-full-3")["ok"] is True
