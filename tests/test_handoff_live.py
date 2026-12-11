"""Handoff with the REAL LLM (router + summary). Marked llm; skipped without an API key.

About 2 Gemini calls (router + summary). Proves the PLAN's "Done when": an angry message
creates a ticket with a useful summary.
"""
import os

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app import tools
from app.graph.builder import build_graph
from tests.test_graph import new_config, say

pytestmark = [
    pytest.mark.llm,
    pytest.mark.skipif(not os.getenv("GOOGLE_API_KEY"), reason="no LLM API key; live test skipped"),
]


def test_live_angry_message_creates_ticket_with_useful_summary():
    graph = build_graph(InMemorySaver())
    state, nodes = say(
        graph,
        new_config(),
        "THIS IS RIDICULOUS!!! ORD-1027 IS LATE AGAIN AND NOBODY HELPS ME. "
        "I'm going to post about this everywhere. meera.joshi@example.com",
    )

    assert nodes == ["router", "handoff"], state["messages"][-1].text
    ticket = tools.get_ticket(state["handoff_ticket_id"])
    assert ticket["reason"] in ("angry", "complaint", "asked_for_human")
    assert ticket["customer_email"] == "meera.joshi@example.com"
    summary = ticket["summary"]
    print(summary)  # visible with pytest -s
    assert "Orders mentioned: ORD-1027" in summary
    assert "(Automatic summary unavailable.)" not in summary  # the LLM summary was used
    problem = next(ln for ln in summary.splitlines() if ln.startswith("Problem:"))
    assert "1027" in problem or "late" in problem.lower() or "delay" in problem.lower()
