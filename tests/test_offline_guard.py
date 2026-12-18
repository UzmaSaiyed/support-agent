"""Step 12: offline tests must work with NO API key (that is how GitHub Actions runs them).

The `no_real_llm` fixture in conftest swaps the real model factory for a guard. These tests
check the guard is really in place, so a later change can't silently bring back real clients.
"""
import pytest

from app import llm
from app.graph.router import RouteDecision
from tests.fakes import OfflineGuardModel


def test_offline_tests_get_a_guard_instead_of_a_real_client():
    assert isinstance(llm.get_chat_model(), OfflineGuardModel)


def test_production_wiring_builds_without_a_key_but_refuses_to_be_called():
    # Same call build_graph makes for any model a test doesn't inject.
    router = llm.get_structured_model(RouteDecision)
    with pytest.raises(RuntimeError, match="REAL LLM"):
        router.invoke("hi")
