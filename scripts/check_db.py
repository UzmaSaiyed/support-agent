"""Quick sanity check: is the DB up and seeded? Run: python -m scripts.check_db"""
from sqlalchemy import func, select

from app.db.database import SessionLocal
from app.db.models import Order


def main() -> None:
    with SessionLocal() as session:
        count = session.scalar(select(func.count()).select_from(Order))
        print(f"Orders in database: {count}")

        orders = session.scalars(select(Order).order_by(Order.id).limit(5)).all()
        for o in orders:
            delivered = o.delivered_at.date() if o.delivered_at else "-"
            print(
                f"{o.id}  {o.status.value:<10} Rs.{o.total:>10}  {o.customer.email:<30} "
                f"created {o.created_at.date()}  delivered {delivered}  "
                f"{o.carrier or '-'} {o.tracking_number or '-'}"
            )


if __name__ == "__main__":
    main()
