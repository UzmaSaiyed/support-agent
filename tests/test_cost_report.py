"""Step 10: scripts/cost_report.py (numbers from the conversation_metrics table)."""
from decimal import Decimal

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from app.db.database import SessionLocal
from app.observability import UsageTracker, save_metrics
from scripts.cost_report import build_report, print_report
from tests.fakes import with_usage


def record(thread_id: str, channel: str, turns: int, *calls: tuple[int, int, str]) -> None:
    usage = UsageTracker()
    for inp, out, model in calls:
        usage.on_llm_end(LLMResult(generations=[[ChatGeneration(message=with_usage(AIMessage("x"), inp, out, model))]]))
    save_metrics(thread_id, channel, usage, turns=turns, intent="order")


def test_average_cost_per_conversation():
    # $0.0008 + $0.0016 -> average $0.0012 (exact Decimal maths, done by Postgres SUM).
    record("t-cheap", "web", 1, (1000, 200, "gemini-3.5-flash-lite"))
    record("t-pricey", "cli", 3, (2000, 400, "gemini-3.5-flash-lite"))
    with SessionLocal() as session:
        report = build_report(session)
        web_only = build_report(session, channel="web")

    assert report.conversations == 2
    assert report.total_cost == Decimal("0.0024")
    assert report.avg_cost_per_conversation == Decimal("0.0012")
    assert report.avg_cost_per_turn == Decimal("0.0006")  # 4 turns
    assert [m.thread_id for m in report.top] == ["t-pricey", "t-cheap"]  # most expensive first
    assert (web_only.conversations, web_only.total_cost) == (1, Decimal("0.0008"))


def test_report_prints_average_and_warns_about_unpriced(capsys):
    record("t-1", "web", 1, (1000, 200, "gemini-3.5-flash-lite"), (10, 10, "unknown-model"))
    with SessionLocal() as session:
        print_report(build_report(session), None)
    out = capsys.readouterr().out
    assert "AVG COST PER CONVERSATION:     $0.000800" in out
    assert "WARNING: 1 LLM calls" in out


def test_empty_table_says_so(capsys):
    with SessionLocal() as session:
        report = build_report(session)
        print_report(report, None)
    assert report.conversations == 0 and report.avg_cost_per_conversation == 0
    assert "No conversations recorded yet" in capsys.readouterr().out
