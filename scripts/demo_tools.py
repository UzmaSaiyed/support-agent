"""Call each tool once and print the result. Run: python -m scripts.demo_tools

Reseeds the DB first so the output is the same every time you run it (on the same day).
"""
import json
from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from app.db.database import SessionLocal
from app.db.models import Order, OrderStatus
from app.tools import get_order_status, get_refund_status, initiate_refund, list_customer_orders
from scripts import seed_db


def show(title: str, result: dict) -> None:
    print(f"\n=== {title}")
    print(json.dumps(result, indent=2, ensure_ascii=False))


def main() -> None:
    seed_db.main()

    # Pick a refundable order by query (ids shift day to day, see PROGRESS.md).
    cutoff = datetime.now(timezone.utc) - timedelta(days=30)
    with SessionLocal() as session:
        recent = session.scalars(
            select(Order)
            .where(Order.status == OrderStatus.delivered, Order.delivered_at >= cutoff)
            .order_by(Order.id)
        ).first()

    show(f"get_order_status('{recent.id}')", get_order_status(recent.id))
    show("get_order_status('ORD-9999')", get_order_status("ORD-9999"))
    show("get_order_status('hello')", get_order_status("hello"))
    show("list_customer_orders('priya.sharma@example.com')", list_customer_orders("priya.sharma@example.com"))
    show("initiate_refund (valid)", initiate_refund(recent.id, "500.00", "Item damaged", "demo-key-1"))
    show("initiate_refund (same key again)", initiate_refund(recent.id, "500.00", "Item damaged", "demo-key-1"))
    show("initiate_refund (too much)", initiate_refund(recent.id, "99999.00", "Refund all", "demo-key-2"))
    show(f"get_refund_status('{recent.id}')", get_refund_status(recent.id))


if __name__ == "__main__":
    main()
