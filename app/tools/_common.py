"""Shared helpers so every tool returns the same result shape.

Success: {"ok": True, ...data}
Failure: {"ok": False, "error": "<code>", "message": "<text for the LLM>"}

The short `error` code is for code (later steps count failures, pick a reply);
the `message` is for the LLM to explain the problem to the customer.
"""
import functools
import logging
from collections.abc import Callable
from datetime import datetime
from decimal import Decimal
from typing import Any

from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

logger = logging.getLogger(__name__)

ToolResult = dict[str, Any]


def ok(**data: Any) -> ToolResult:
    return {"ok": True, **data}


def fail(error: str, message: str) -> ToolResult:
    return {"ok": False, "error": error, "message": message}


def money(value: Decimal) -> str:
    # Money leaves the tool as a string like "2499.00": exact, and JSON-safe
    # (json.dumps can't handle Decimal, and float would lose precision).
    return f"{value:.2f}"


def iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


def _validation_message(exc: ValidationError) -> str:
    # Turn Pydantic's detailed error list into one short line, e.g.
    # "order_id: Value error, order id must look like ORD-1234".
    parts = []
    for err in exc.errors():
        field = ".".join(str(p) for p in err["loc"]) or "input"
        parts.append(f"{field}: {err['msg']}")
    return "; ".join(parts)


def safe_tool(func: Callable[..., ToolResult]) -> Callable[..., ToolResult]:
    """Decorator: never let a raw exception reach the agent.

    Bad input -> invalid_input. Database trouble -> database_error (details go to the
    log, not to the LLM, so we don't leak SQL or connection info into a chat).
    """

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> ToolResult:
        try:
            return func(*args, **kwargs)
        except ValidationError as exc:
            return fail("invalid_input", _validation_message(exc))
        except SQLAlchemyError:
            logger.exception("Database error in tool %s", func.__name__)
            return fail("database_error", "The store database is unavailable. Please try again later.")

    return wrapper
