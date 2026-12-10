"""Read-only order tools."""
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.db.database import SessionLocal
from app.db.models import Customer, Order, OrderItem
from app.tools._common import ToolResult, fail, iso, money, ok, safe_tool
from app.tools.schemas import CustomerEmailInput, OrderIdInput


def _order_summary(order: Order) -> dict:
    return {
        "order_id": order.id,
        "status": order.status.value,
        "total": money(order.total),
        "created_at": iso(order.created_at),
        "delivered_at": iso(order.delivered_at),
    }


@safe_tool
def get_order_status(order_id: str) -> ToolResult:
    """Look up one order: status, items, total, carrier, tracking number and dates."""
    args = OrderIdInput(order_id=order_id)

    # One short session per tool call: open, read, close. No state leaks between calls.
    with SessionLocal() as session:
        # selectinload fetches all items (and their products) in a fixed number of queries,
        # instead of one extra query per item (the "N+1 query" problem).
        stmt = (
            select(Order)
            .where(Order.id == args.order_id)
            .options(selectinload(Order.items).selectinload(OrderItem.product))
        )
        order = session.scalars(stmt).one_or_none()
        if order is None:
            return fail("order_not_found", f"No order found with id {args.order_id}.")

        return ok(
            **_order_summary(order),
            carrier=order.carrier,
            tracking_number=order.tracking_number,
            items=[
                {
                    "product": item.product.name,
                    "quantity": item.quantity,
                    "unit_price": money(item.unit_price),
                }
                for item in order.items
            ],
        )


@safe_tool
def list_customer_orders(email: str) -> ToolResult:
    """List all orders of the customer with this email, newest first."""
    args = CustomerEmailInput(email=email)

    with SessionLocal() as session:
        customer = session.scalars(
            select(Customer).where(Customer.email == args.email)
        ).one_or_none()
        if customer is None:
            return fail("customer_not_found", f"No customer found with email {args.email}.")

        orders = session.scalars(
            select(Order)
            .where(Order.customer_id == customer.id)
            .order_by(Order.created_at.desc())
        ).all()

        return ok(
            customer_name=customer.name,
            email=customer.email,
            orders=[_order_summary(o) for o in orders],
        )
