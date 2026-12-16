"""LLM prices and the cost of one call.

Cost = tokens / 1,000,000 x price per 1M tokens, computed with Decimal (money rule: never float).

Prices are kept in code (not .env) because they are facts with a source, reviewed in git like
any other code change. When you switch model or Google changes prices, update this table.
"""
import logging
from decimal import Decimal

logger = logging.getLogger(__name__)

ONE_MILLION = Decimal(1_000_000)
# conversation_metrics.cost_usd is Numeric(16, 8). Prices here must have at most 2 decimals,
# or a cost could need more than 8 decimals and Postgres would round it.

# USD per 1M tokens, Standard paid tier, text input.
# Source: https://ai.google.dev/gemini-api/docs/pricing (checked 2026-12-16).
# Gemini bills "thinking" tokens as output; langchain-google-genai already adds them into
# usage_metadata["output_tokens"], so output_tokens x output price is the full bill.
# The free tier costs $0, but we report the PAID price: "what would this cost in production".
MODEL_PRICES: dict[str, tuple[Decimal, Decimal]] = {
    # model name: (input price, output price)
    "gemini-3.5-flash-lite": (Decimal("0.30"), Decimal("2.50")),
    "gemini-3.1-flash-lite": (Decimal("0.25"), Decimal("1.50")),
}

_warned: set[str] = set()


def cost_of(model: str | None, input_tokens: int, output_tokens: int) -> Decimal | None:
    """USD cost of one LLM call, or None if we have no price for this model.

    None (not 0) on purpose: "unknown" must not look like "free". The caller counts these
    calls as unpriced, and the cost report warns about them.
    """
    prices = MODEL_PRICES.get(model or "")
    if prices is None:
        if model not in _warned:  # warn once per model, not on every call
            _warned.add(model)
            logger.warning("No price for model %r; add it to app/pricing.py. Its cost is not counted.", model)
        return None
    input_price, output_price = prices
    return (Decimal(input_tokens) * input_price + Decimal(output_tokens) * output_price) / ONE_MILLION
