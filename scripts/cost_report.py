"""How much does a support conversation cost? Reads the conversation_metrics table (Step 10).

    python -m scripts.cost_report                 # all conversations
    python -m scripts.cost_report --channel web   # only chats started in the web widget
    python -m scripts.cost_report --top 10        # show the 10 most expensive conversations

Costs are Gemini's PAID list prices (app/pricing.py), even if your key is on the free tier:
the question is "what would this cost in production".
"""
import argparse
import sys
from dataclasses import dataclass
from decimal import Decimal

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.database import SessionLocal
from app.db.models import ConversationMetrics as M

ZERO = Decimal("0")


@dataclass
class CostReport:
    conversations: int
    turns: int
    llm_calls: int
    failed_llm_calls: int
    unpriced_calls: int
    input_tokens: int
    output_tokens: int
    total_cost: Decimal
    top: list[M]

    @property
    def avg_cost_per_conversation(self) -> Decimal:
        return self.total_cost / self.conversations if self.conversations else ZERO

    @property
    def avg_cost_per_turn(self) -> Decimal:
        return self.total_cost / self.turns if self.turns else ZERO

    @property
    def avg_turns_per_conversation(self) -> Decimal:
        return Decimal(self.turns) / self.conversations if self.conversations else ZERO


def build_report(session: Session, channel: str | None = None, top: int = 5) -> CostReport:
    """All the numbers, computed by SQL (SUM over Numeric stays exact; Python gets Decimal)."""
    where = [M.channel == channel] if channel else []
    totals = session.execute(
        select(
            func.count(),
            func.coalesce(func.sum(M.turns), 0),
            func.coalesce(func.sum(M.llm_calls), 0),
            func.coalesce(func.sum(M.failed_llm_calls), 0),
            func.coalesce(func.sum(M.unpriced_calls), 0),
            func.coalesce(func.sum(M.input_tokens), 0),
            func.coalesce(func.sum(M.output_tokens), 0),
            func.coalesce(func.sum(M.cost_usd), ZERO),
        ).where(*where)
    ).one()
    most_expensive = session.scalars(
        select(M).where(*where).order_by(M.cost_usd.desc(), M.thread_id).limit(top)
    ).all()
    return CostReport(*(int(v) for v in totals[:7]), total_cost=Decimal(totals[7]), top=list(most_expensive))


def money(value: Decimal) -> str:
    # 6 decimals for DISPLAY only (one conversation costs a fraction of a cent); the DB keeps 8.
    return f"${value.quantize(Decimal('0.000001'))}"


def print_report(r: CostReport, channel: str | None) -> None:
    title = f"Cost report ({channel or 'all channels'})"
    print(title)
    print("=" * len(title))
    if not r.conversations:
        print("No conversations recorded yet. Chat with the bot first (web or python -m scripts.chat_cli).")
        return
    print(f"Conversations:                 {r.conversations}")
    print(f"Customer turns:                {r.turns} (avg {r.avg_turns_per_conversation:.1f} per conversation)")
    print(f"LLM calls:                     {r.llm_calls} (+ {r.failed_llm_calls} failed)")
    print(f"Tokens:                        {r.input_tokens} in + {r.output_tokens} out")
    print(f"Total cost:                    {money(r.total_cost)}")
    print(f"AVG COST PER CONVERSATION:     {money(r.avg_cost_per_conversation)}")
    print(f"Avg cost per turn:             {money(r.avg_cost_per_turn)}")
    print(f"Per 1,000 conversations:       ${(r.avg_cost_per_conversation * 1000).quantize(Decimal('0.01'))}")
    if r.unpriced_calls:
        print(f"WARNING: {r.unpriced_calls} LLM calls used a model with no price in app/pricing.py; "
              "their cost is NOT included.")
    print(f"\nMost expensive conversations (top {len(r.top)}):")
    for m in r.top:
        print(f"  {m.thread_id:<24} {m.channel:<5} {m.turns:>3} turns  {m.llm_calls:>3} calls  "
              f"{money(m.cost_usd)}  last intent={m.last_intent or '-'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Average LLM cost per conversation.")
    parser.add_argument("--channel", choices=["web", "cli", "staff"], help="only conversations started here")
    parser.add_argument("--top", type=int, default=5, help="how many expensive conversations to list")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    with SessionLocal() as session:
        print_report(build_report(session, args.channel, args.top), args.channel)


if __name__ == "__main__":
    main()
