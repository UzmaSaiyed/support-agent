"""Reset and seed the mock store database. Run: python -m scripts.seed_db

Deterministic: a random generator seeded with 42 plus dates anchored to today's midnight
(UTC) mean every run on the same day produces exactly the same rows. Tests can rely on
specific orders.

The generator is OUR OWN random.Random(42), never random.seed(42) on Python's global one.
Other libraries use the global generator too: OpenTelemetry (under Langfuse) makes trace and
span ids with it. Reseeding it before every eval case (Step 11) gave every case the SAME trace
id, so Langfuse merged all eval cases into one trace.
"""
import random
from datetime import datetime, time, timedelta, timezone
from decimal import Decimal

from app.db.database import Base, SessionLocal, engine
from app.db.models import Customer, Order, OrderItem, OrderStatus, Product

# Importing models above registers all tables on Base.metadata before create_all.

CUSTOMERS = [
    ("Priya Sharma", "priya.sharma@example.com", "+91-9810000001"),
    ("Rahul Verma", "rahul.verma@example.com", "+91-9810000002"),
    ("Ananya Iyer", "ananya.iyer@example.com", "+91-9810000003"),
    ("Arjun Reddy", "arjun.reddy@example.com", "+91-9810000004"),
    ("Sneha Patel", "sneha.patel@example.com", "+91-9810000005"),
    ("Vikram Singh", "vikram.singh@example.com", "+91-9810000006"),
    ("Kavya Nair", "kavya.nair@example.com", "+91-9810000007"),
    ("Rohan Gupta", "rohan.gupta@example.com", "+91-9810000008"),
    ("Meera Joshi", "meera.joshi@example.com", "+91-9810000009"),
    ("Aditya Kumar", "aditya.kumar@example.com", "+91-9810000010"),
]

# Prices as strings -> Decimal, so no float ever touches money.
PRODUCTS = [
    ("Wireless Earbuds", "AUD-001", "2499.00"),
    ("Cotton Kurta", "APP-001", "1299.00"),
    ("Steel Water Bottle", "HOM-001", "599.00"),
    ("Running Shoes", "FTW-001", "3499.00"),
    ("Smart Watch", "ELE-001", "4999.00"),
    ("Backpack 30L", "BAG-001", "1799.00"),
    ("Pressure Cooker 5L", "KIT-001", "2199.00"),
    ("Yoga Mat", "FIT-001", "899.00"),
    ("Desk Lamp LED", "HOM-002", "1149.00"),
    ("Masala Chai Gift Box", "FOD-001", "449.00"),
]

CARRIERS = {"Delhivery": "DL", "Blue Dart": "BD", "Ekart": "EK", "DTDC": "DT"}
NUM_ORDERS = 30
MAX_AGE_DAYS = 45


def _today_midnight_utc() -> datetime:
    return datetime.combine(datetime.now(timezone.utc).date(), time.min, tzinfo=timezone.utc)


def build_orders(
    customers: list[Customer], products: list[Product], today: datetime, rng: random.Random
) -> list[Order]:
    # Pick order ages first and sort oldest-first, so ORD-1001 is the oldest order
    # (ids increase over time, like a real shop).
    ages = sorted((rng.randint(0, MAX_AGE_DAYS) for _ in range(NUM_ORDERS)), reverse=True)

    orders = []
    for i, age in enumerate(ages):
        created_at = today - timedelta(days=age) + timedelta(
            hours=rng.randint(8, 21), minutes=rng.randint(0, 59)
        )
        delivery_days = rng.randint(3, 7)  # how long shipping takes for this order

        # Status follows from the order's age: old orders are delivered, recent ones are
        # still on the way. A few are cancelled to give us that case too.
        if rng.random() < 0.1:
            status = OrderStatus.cancelled
        elif age > delivery_days:
            status = OrderStatus.delivered
        elif age >= 1:
            status = OrderStatus.shipped
        else:
            status = OrderStatus.placed

        order = Order(
            id=f"ORD-{1001 + i}",
            customer=rng.choice(customers),
            status=status,
            created_at=created_at,
        )

        if status in (OrderStatus.shipped, OrderStatus.delivered):
            carrier = rng.choice(list(CARRIERS))
            order.carrier = carrier
            order.tracking_number = f"{CARRIERS[carrier]}{rng.randint(10**9, 10**10 - 1)}"
        if status == OrderStatus.delivered:
            order.delivered_at = created_at + timedelta(days=delivery_days)

        # 1-3 distinct products; total is computed from items so it is always consistent.
        for product in rng.sample(products, k=rng.randint(1, 3)):
            order.items.append(
                OrderItem(product=product, quantity=rng.randint(1, 2), unit_price=product.price)
            )
        order.total = sum((it.unit_price * it.quantity for it in order.items), Decimal("0.00"))
        orders.append(order)
    return orders


def report_test_cases(orders: list[Order], today: datetime) -> None:
    """Print one example order per case that Step 2 tests need, and fail loudly if any is missing."""
    cutoff = today - timedelta(days=30)
    cases = {
        "delivered, within 30 days": [
            o for o in orders if o.status == OrderStatus.delivered and o.delivered_at >= cutoff
        ],
        "delivered, older than 30 days": [
            o for o in orders if o.status == OrderStatus.delivered and o.delivered_at < cutoff
        ],
        "shipped": [o for o in orders if o.status == OrderStatus.shipped],
        "cancelled": [o for o in orders if o.status == OrderStatus.cancelled],
    }
    print("Example orders for tests:")
    for name, matches in cases.items():
        if not matches:
            raise RuntimeError(f"Seed data has no order for case: {name}")
        print(f"  {name:<32} {', '.join(o.id for o in matches[:3])}")


def main() -> None:
    rng = random.Random(42)  # same numbers as random.seed(42), without touching global state
    today = _today_midnight_utc()

    # Drop + create gives a clean, known state every time (dev/test only!).
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)

    with SessionLocal() as session:
        customers = [
            Customer(name=n, email=e, phone=p, created_at=today - timedelta(days=90 - i))
            for i, (n, e, p) in enumerate(CUSTOMERS)
        ]
        products = [Product(name=n, sku=s, price=Decimal(p)) for n, s, p in PRODUCTS]
        orders = build_orders(customers, products, today, rng)

        session.add_all(customers + products + orders)
        session.commit()

        print(f"Seeded {len(customers)} customers, {len(products)} products, {len(orders)} orders.")
        report_test_cases(orders, today)


if __name__ == "__main__":
    main()
