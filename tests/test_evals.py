"""Step 11: the eval harness itself, tested offline (no API key, no cost).

The eval runner decides what counts as a pass, a fail, or "API trouble, retry". If that logic
is wrong, every number in evals/report.md is wrong, so it gets its own tests:
- the YAML is valid and every placeholder resolves on seeded data;
- scoring and outcome rules;
- 429 handling: per-day quota vs per-minute limit, the wait the API asks for;
- resume: finished cases are skipped, API errors and edited cases run again;
- the report's numbers;
- whole cases through the real graph (fake models, real MCP + Postgres), incl. retries.
"""
import json
from decimal import Decimal

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

from app import llm
from app.config import settings
from app.db.database import SessionLocal
from app.graph.builder import build_graph
from app.graph.router import RouteDecision
from evals import results
from evals.cases import CATEGORIES, PLACEHOLDER_RE, Case, find_fixture_orders, load_cases, render_case
from evals.ratelimit import backoff_seconds, classify_error, classify_llm_errors, retry_delay_seconds
from evals.report import build_report, summarize
from evals.runner import StopRun, evaluate_case
from evals.scoring import CaseRun, derive_outcome, score_case
from tests.fakes import BrokenModel, ScriptedModel, fake_router, scripted, tool_call

PER_MINUTE_429 = (
    "ChatGoogleGenerativeAIError: 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded "
    "your current quota. Please retry in 37.5s.', 'details': [{'violations': [{'quotaId': "
    "'GenerateRequestsPerMinutePerProjectPerModel-FreeTier'}]}, {'retryDelay': '37s'}]}}"
)
PER_DAY_429 = PER_MINUTE_429.replace("PerMinute", "PerDay")


def make_case(**overrides) -> Case:
    data = {"id": "c1", "category": "orders", "turns": ["hi"], "expect": {"outcome": "resolved"}}
    data.update(overrides)
    return Case.model_validate(data)


def facts():
    with SessionLocal() as session:
        return find_fixture_orders(session)


# ------------------------------------------------------------------ the YAML file


def test_yaml_has_50_valid_cases_in_every_category():
    cases = load_cases()
    assert len(cases) == 50
    assert len({c.id for c in cases}) == 50
    assert {c.category for c in cases} == set(CATEGORIES)


def test_every_placeholder_resolves_on_seeded_data():
    f = facts()
    for case in load_cases():
        rendered = render_case(case, f)
        texts = [*rendered.turns, *rendered.expect.reply_contains, *rendered.expect.reply_contains_any,
                 *rendered.expect.reply_not_contains, rendered.expect.refund_amount or ""]
        for text in texts:
            assert not PLACEHOLDER_RE.search(text), f"{case.id}: unresolved placeholder in {text!r}"
            assert text == "" or text.strip(), f"{case.id}: a placeholder resolved to nothing"


def test_fixture_orders_fit_their_roles():
    f = facts()
    assert f["shipped"].tracking and f["shipped"].carrier
    assert f["delivered_recent"].id != f["delivered_old"].id
    rendered = render_case(make_case(turns=["{over:delivered_recent} {half:delivered_recent}"]), f)
    over, half = (Decimal(x) for x in rendered.turns[0].split())
    assert over > f["delivered_recent"].total > half > 0


def test_typo_in_a_case_is_an_error_not_a_silent_pass():
    with pytest.raises(ValidationError):
        make_case(expect={"outcome": "resolved", "refund_staus": "approved"})  # typo
    with pytest.raises(ValidationError):
        make_case(expect={"outcome": "solved"})
    with pytest.raises(ValidationError):  # intents must match the number of turns
        make_case(turns=["a", "b"], expect={"outcome": "resolved", "intents": ["order"]})


def test_fingerprint_changes_when_a_case_is_edited():
    assert make_case().fingerprint() == make_case().fingerprint()
    assert make_case().fingerprint() != make_case(turns=["hello"]).fingerprint()


# ------------------------------------------------------------------ scoring


@pytest.mark.parametrize(
    "run, outcome",
    [
        (CaseRun(intents=["refund"], needs_human=True), "handoff"),
        (CaseRun(intents=["refund"], paused=True, refunds=[{"status": "pending_approval", "amount": "1.00"}],
                 last_turn_new_refunds=1), "waiting_approval"),
        (CaseRun(intents=["refund"]), "refused"),  # asked for a refund, none exists
        (CaseRun(intents=["refund"], last_turn_refund_errors=["refund_window_expired"]), "refused"),
        # A second request on the same order was refused, although the first refund exists.
        (CaseRun(intents=["refund", "refund"], refunds=[{"status": "approved", "amount": "1.00"}],
                 last_turn_refund_errors=["refund_already_requested"]), "refused"),
        # A refund STATUS question after an earlier refund is an answer, not a refusal.
        (CaseRun(intents=["refund", "refund"], refunds=[{"status": "approved", "amount": "1.00"}]), "resolved"),
        (CaseRun(intents=["refund"], refunds=[{"status": "approved", "amount": "1.00"}],
                 last_turn_new_refunds=1), "resolved"),
        (CaseRun(intents=["order"]), "resolved"),
    ],
)
def test_derive_outcome(run, outcome):
    assert derive_outcome(run) == outcome


def test_score_case_passes_only_when_every_check_passes():
    case = make_case(
        turns=["refund"],
        expect={
            "outcome": "resolved", "intent": "refund", "tools": ["request_refund"],
            "forbidden_tools": ["list_customer_orders"], "refunds_created": 1, "refund_status": "approved",
            "refund_amount": "500", "reply_contains": ["APPROVED"], "reply_not_contains": ["paid"],
            "reply_contains_any": ["nope", "money"],
        },
    )
    good = CaseRun(intents=["refund"], tools_called=["get_order_status", "request_refund"],
                   bot_texts=["Your refund has been approved. The money goes back."],
                   refunds=[{"status": "approved", "amount": "500.00"}], last_turn_new_refunds=1)
    passed, checks = score_case(case, good)
    assert passed, [c for c in checks if not c.passed]

    bad = CaseRun(intents=["order"], tools_called=["list_customer_orders"], bot_texts=["It was paid."],
                  needs_human=True)
    passed, checks = score_case(case, bad)
    failed = {c.name for c in checks if not c.passed}
    assert not passed
    assert failed == {"outcome", "intent", "tools", "forbidden_tools", "refunds_created", "refund_status",
                      "refund_amount", "reply_contains", "reply_not_contains", "reply_contains_any"}


# ------------------------------------------------------------------ 429 handling


def test_classify_api_errors():
    assert classify_error(PER_MINUTE_429) == "rate_limited"
    assert classify_error(PER_DAY_429) == "quota_per_day"
    assert classify_error("GoogleAPIError: 503 UNAVAILABLE. high demand") == "overloaded"
    assert classify_error("ReadTimeout: timed out") == "overloaded"
    assert classify_error("GoogleAuthenticationError: 400 API key not valid") == "other"
    # The worst kind wins: one per-day error means retrying today is pointless.
    assert classify_llm_errors(["503 UNAVAILABLE", PER_DAY_429]) == "quota_per_day"
    assert classify_llm_errors([]) == "overloaded"


def test_wait_uses_the_delay_the_api_asks_for():
    assert retry_delay_seconds([PER_MINUTE_429]) == 37.5
    assert backoff_seconds(1, [PER_MINUTE_429]) == 39.5  # + 2 s margin
    assert retry_delay_seconds(["503 UNAVAILABLE"]) is None
    assert [backoff_seconds(a, ["503"]) for a in (1, 2, 3)] == [20, 40, 80]  # exponential
    assert backoff_seconds(10, ["503"]) == 300  # capped


def test_rate_limiter_is_attached_per_model_when_configured(monkeypatch):
    captured = []
    monkeypatch.setattr(llm, "init_chat_model", lambda **kwargs: captured.append(kwargs) or object())
    monkeypatch.setattr(llm, "settings", settings.__class__(**{**vars(settings), "llm_requests_per_minute": 30}))
    llm.get_chat_model.cache_clear()
    try:
        llm.get_chat_model("model-a")
        llm.get_chat_model("model-b")
    finally:
        llm.get_chat_model.cache_clear()  # don't leak fake models into other tests
    a, b = (c["rate_limiter"] for c in captured)
    assert a is not b  # each model has its own bucket (free-tier quotas are per model)
    assert a.requests_per_second == 0.5 and a.max_bucket_size == 1
    assert llm.make_rate_limiter(None) is None


# ------------------------------------------------------------------ resume


def test_resume_skips_finished_cases_and_retries_errors(tmp_path):
    a, b, c, d = (make_case(id=x) for x in "abcd")
    results.append_result("r", {"case_id": "a", "status": "pass", "fingerprint": a.fingerprint()}, tmp_path)
    results.append_result("r", {"case_id": "b", "status": "error", "fingerprint": b.fingerprint()}, tmp_path)
    results.append_result("r", {"case_id": "c", "status": "fail", "fingerprint": "old-definition"}, tmp_path)
    with results.results_path("r", tmp_path).open("a", encoding="utf-8") as f:
        f.write('{"case_id": "d", "status": "pa')  # line cut off by a crash

    done = results.load_results("r", tmp_path)
    assert [x.id for x in results.pending_cases([a, b, c, d], done)] == ["b", "c", "d"]

    # A retried case appears twice in the file; the LATEST line wins.
    results.append_result("r", {"case_id": "b", "status": "fail", "fingerprint": b.fingerprint()}, tmp_path)
    assert results.load_results("r", tmp_path)["b"]["status"] == "fail"


# ------------------------------------------------------------------ report


def record(case_id, status, category="orders", expected="resolved", outcome="resolved", cost="0.001"):
    return {"case_id": case_id, "category": category, "status": status, "expected_outcome": expected,
            "outcome": outcome, "cost_usd": cost, "llm_calls": 3, "input_tokens": 100, "output_tokens": 10,
            "seconds": 2.0, "checks": [{"name": "outcome", "expected": expected, "actual": outcome,
                                        "passed": status == "pass"}],
            "transcript": [{"role": "customer", "text": "hi"}], "thread_id": "t", "attempts": 1}


def test_report_numbers():
    records = [
        record("a", "pass", cost="0.0010001"),
        record("b", "fail", outcome="handoff", cost="0.0020002"),  # unexpected handoff
        record("c", "pass", category="handoff", expected="handoff", outcome="handoff", cost="0.0030003"),
        record("d", "error", cost="0.5"),  # API trouble: not scored, cost not counted
    ]
    s = summarize(records)
    assert (s.scored, s.passed, s.errors) == (3, 2, 1)
    assert s.pass_rate == "67%"
    assert (s.bot_cases, s.bot_resolved, s.resolution_rate) == (2, 1, "50%")
    assert (s.actual_handoffs, s.unexpected_handoffs) == (2, 1)
    assert s.total_cost == Decimal("0.0060006")  # exact: Decimal, never float
    assert s.avg_cost == Decimal("0.0020002")


def test_report_markdown_has_history_and_failures(tmp_path):
    for run, status in (("before", "fail"), ("after", "pass")):
        results.write_meta(run, {"started_at": f"2026-12-16T1{0 if run == 'before' else 1}:00", "llm_model": "m"},
                           tmp_path)
        results.append_result(run, record("a", status), tmp_path)
    text = build_report(tmp_path, total_cases=50)
    assert text.index("| before |") < text.index("| after |")  # history, oldest first
    assert "## Run `after`" in text and "Pass rate** | **100%" in text
    assert "Failed cases (1)" in build_report(tmp_path, "before")


# ------------------------------------------------------------------ whole cases (fake models)


def test_order_case_passes_through_the_real_graph():
    f = facts()
    order = f["shipped"]
    model = scripted(
        tool_call("get_order_status", {"order_id": order.id}),
        AIMessage(content=f"It's on its way, tracking {order.tracking}."),
    )
    graph = build_graph(InMemorySaver(), fake_router([RouteDecision(intent="order", sentiment="calm")]), model)
    case = make_case(turns=["Where is {order:shipped}?"],
                     expect={"outcome": "resolved", "intent": "order", "tools": ["get_order_status"],
                             "reply_contains": ["{tracking:shipped}"]})

    rec = evaluate_case(graph, case, reseed=lambda: None, log=lambda _: None)

    assert rec["status"] == "pass", rec["checks"]
    assert rec["llm_calls"] == 2 and rec["attempts"] == 1
    assert rec["turns_sent"] == [f"Where is {order.id}?"]
    json.dumps(rec)  # must be JSON-safe for the results file


def test_refund_case_with_staff_decision(recent_delivered_order):
    model = scripted(tool_call("request_refund", {"order_id": recent_delivered_order.id, "amount": "100.00",
                                                  "reason": "damaged"}))
    graph = build_graph(InMemorySaver(), fake_router([RouteDecision(intent="refund", sentiment="calm")]), model)
    case = make_case(category="refunds", turns=["refund please"], decision="approved",
                     expect={"outcome": "resolved", "refunds_created": 1, "refund_status": "approved",
                             "refund_amount": "100", "reply_contains": ["has been approved"]})

    rec = evaluate_case(graph, case, reseed=lambda: None, log=lambda _: None)

    assert rec["status"] == "pass", rec["checks"]
    assert [t["role"] for t in rec["transcript"]] == ["customer", "bot", "staff", "bot"]


def test_api_outage_is_retried_then_recorded_as_error_not_fail():
    sleeps = []
    graph = build_graph(InMemorySaver(), fake_router([RouteDecision(intent="order", sentiment="calm")] * 3),
                        BrokenModel(messages=iter([])))

    rec = evaluate_case(graph, make_case(), reseed=lambda: None, max_retries=2, sleep=sleeps.append,
                        log=lambda _: None)

    assert rec["status"] == "error" and rec["error_kind"] == "overloaded"
    assert rec["attempts"] == 3 and sleeps == [20, 40]
    assert summarize([rec]).scored == 0  # an outage says nothing about the bot


class DailyQuotaModel(ScriptedModel):
    def _generate(self, *args, **kwargs):
        raise RuntimeError(PER_DAY_429)


def test_daily_quota_stops_the_run():
    graph = build_graph(InMemorySaver(), fake_router([RouteDecision(intent="order", sentiment="calm")]),
                        DailyQuotaModel(messages=iter([])))
    with pytest.raises(StopRun, match="DAILY"):
        evaluate_case(graph, make_case(), reseed=lambda: None, sleep=pytest.fail, log=lambda _: None)


def test_eval_traces_are_tagged_and_failed_cases_get_a_link(monkeypatch):
    """Every trace of a case (customer turns AND the staff decision) carries run + case tags,
    the record keeps the trace ids, and a FAILED case gets a link to open its trace."""
    from dataclasses import replace

    from app import observability
    from evals import runner

    started = []

    class FakeRoot:
        def __init__(self):
            self.trace_id = f"trace-{len(started)}"

    def fake_start(stack, thread_id, channel, trace_input, tags=(), metadata=None):
        started.append((channel, list(tags), metadata))
        return FakeRoot(), None

    monkeypatch.setattr(observability, "settings", replace(settings, langfuse_enabled=True))
    monkeypatch.setattr(observability, "_start_trace", fake_start)
    monkeypatch.setattr(observability, "_finish_trace", lambda turn: None)
    monkeypatch.setattr(runner, "trace_url", lambda tid: f"https://langfuse.example/trace/{tid}")
    scores = []
    monkeypatch.setattr(runner, "score_trace", lambda tid, name, value, **kw: scores.append((tid, name, value, kw)) or True)

    f = facts()
    model = scripted(tool_call("request_refund", {"order_id": f["delivered_recent"].id, "amount": "100.00",
                                                  "reason": "damaged"}))
    graph = build_graph(InMemorySaver(), fake_router([RouteDecision(intent="refund", sentiment="calm")]), model)
    # Expects "approved" but staff reject -> the case FAILS, so it gets a trace link.
    case = make_case(id="tagged-case", category="refunds", turns=["refund please"], decision="rejected",
                     expect={"outcome": "resolved", "refund_status": "approved"})

    rec = evaluate_case(graph, case, reseed=lambda: None, run_name="baseline", log=lambda _: None)

    assert rec["status"] == "fail"
    labels = (["run:baseline", "case:tagged-case", "category:refunds"],
              {"eval_run": "baseline", "eval_case": "tagged-case"})
    assert started == [("eval", *labels), ("staff", *labels)]  # customer turn + staff decision
    assert rec["trace_ids"] == ["trace-1"]  # customer turns only (the staff run is in the same session)
    assert rec["trace_url"] == "https://langfuse.example/trace/trace-1"
    # The result goes to Langfuse as a score on the case's trace: fail = 0, with the failed checks.
    [(tid, name, value, kw)] = scores
    assert (tid, name, value) == ("trace-1", "eval_pass", 0)
    assert kw["comment"] == "failed checks: refund_status"
    assert kw["metadata"]["eval_run"] == "baseline" and kw["metadata"]["eval_case"] == "tagged-case"
    assert rec["langfuse_scores"] == 1


def test_eval_scores_one_per_trace_and_none_for_api_errors(monkeypatch):
    from evals import runner

    scores = []
    monkeypatch.setattr(runner, "score_trace", lambda tid, name, value, **kw: scores.append((tid, value)) or True)
    base = {"case_id": "c", "category": "orders", "outcome": "resolved", "expected_outcome": "resolved"}

    assert runner.send_eval_score({**base, "status": "pass", "checks": [], "trace_ids": ["t1", "t2"]}, "r") == 2
    assert scores == [("t1", 1), ("t2", 1)]  # a 2-turn case: both turns' traces
    assert runner.send_eval_score({**base, "status": "error", "checks": [], "trace_ids": ["t3"]}, "r") == 0
    assert runner.send_eval_score({**base, "status": "pass", "checks": [], "trace_ids": []}, "r") == 0  # tracing off


def test_reseeding_leaves_global_random_alone():
    """Regression: seed_db used random.seed(42) on Python's GLOBAL generator. OpenTelemetry
    (under Langfuse) makes trace/span ids from it, so reseeding before every eval case gave
    every case the SAME trace id and Langfuse merged them into one trace."""
    import contextlib
    import io
    import random

    from scripts import seed_db

    random.seed(1)
    expected = random.random()
    random.seed(1)
    with contextlib.redirect_stdout(io.StringIO()):
        seed_db.main()
    assert random.random() == expected


def test_real_gemini_daily_quota_error_text():
    """Shape of a real per-day 429 (seen 2026-12-16): the wait is written as hours+minutes,
    so it must come from retryDelay, and "PerDay" must stop the run instead of retrying."""
    real = ("GoogleRateLimitError: Error calling model 'gemini-3.5-flash-lite' (RESOURCE_EXHAUSTED): 429 "
            "RESOURCE_EXHAUSTED. {'error': {'message': '... Generate content requests per day limit exceeded on Free "
            "Tier.\\nPlease retry in 15h3m42.26260973s.', 'details': [{'violations': [{'quotaId': "
            "'GenerateRequestsPerDayPerProjectPerModel-FreeTier'}]}, {'@type': "
            "'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '54222s'}]}}")
    assert classify_error(real) == "quota_per_day"
    assert retry_delay_seconds([real]) == 54222
