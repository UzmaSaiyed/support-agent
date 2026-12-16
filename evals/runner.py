"""Run scripted conversations through the real graph and record scored results.

Imports `app`, so evals/run_evals.py must set DATABASE_URL etc. BEFORE importing this module.
Tests import it too (pytest's conftest has already pointed everything at the test database).

One case, step by step:
1. Reseed the database (every case starts from the same data, so cases can't affect each other).
2. Fill in placeholders ({order:shipped} -> a real order id).
3. Send the customer turns one by one through observe_turn (cost) + graph.invoke.
4. If the chat pauses for a refund and the case has a decision, apply it like staff would
   (app.approvals.apply_decision, the same code the admin page uses).
5. If a turn got the "assistant is busy" reply, the API failed: retry the whole case later.
6. Otherwise score it and append the result to evals/results/<run>.jsonl.
"""
import logging
import subprocess
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy import select

from app.approvals import apply_decision
from app.config import settings
from app.conversation import bot_texts, config_for, pending_approval
from app.db.database import SessionLocal
from app.db.models import Refund
from app.graph.handoff import tool_error
from app.graph.nodes import LLM_UNAVAILABLE_REPLY
from app.observability import observe_turn, score_trace, trace_url
from evals.cases import Case, OrderFacts, find_fixture_orders, render_case
from evals.ratelimit import ErrorKind, ErrorRecorder, backoff_seconds, classify_llm_errors
from evals.results import append_result
from evals.scoring import CaseRun, derive_outcome, score_case

logger = logging.getLogger(__name__)


class StopRun(Exception):
    """Retrying won't help (daily quota used up, bad API key...): stop, keep what's saved."""


@dataclass
class Execution:
    """One attempt at one case."""

    thread_id: str
    run: CaseRun
    transcript: list[dict] = field(default_factory=list)
    llm_calls: int = 0
    failed_llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: Decimal = Decimal("0")
    seconds: float = 0.0
    llm_errors: list[str] = field(default_factory=list)
    trace_ids: list[str] = field(default_factory=list)  # one Langfuse trace per graph run (when tracing is on)
    api_failed: bool = False  # a turn got LLM_UNAVAILABLE_REPLY: every model failed


def _refunds_of(thread_id: str) -> list[dict]:
    with SessionLocal() as session:
        rows = session.scalars(select(Refund).where(Refund.thread_id == thread_id).order_by(Refund.id)).all()
        return [{"id": r.id, "status": r.status.value, "amount": f"{r.amount:.2f}"} for r in rows]


def trace_labels(run_name: str, case: Case) -> tuple[list[str], dict[str, str]]:
    """Langfuse tags + metadata for every trace of this case (customer turns AND the staff
    decision). Tags are what the Langfuse trace table filters on; channel "eval" is added by
    observe_turn itself. Session = thread_id groups the case's traces into one conversation."""
    tags = [f"run:{run_name}", f"case:{case.id}", f"category:{case.category}"]
    return tags, {"eval_run": run_name, "eval_case": case.id}


def run_conversation(graph: CompiledStateGraph, case: Case, thread_id: str, run_name: str = "adhoc") -> Execution:
    """Send the (rendered) case's turns to the graph and collect what happened."""
    config = config_for(thread_id)
    recorder = ErrorRecorder()
    ex = Execution(thread_id=thread_id, run=CaseRun())
    tags, metadata = trace_labels(run_name, case)
    started = time.monotonic()

    for text in case.turns:
        if pending_approval(graph, config):
            # Still paused for a refund (case has no decision): the API wouldn't pass more
            # messages to the graph either, so the conversation ends here.
            break
        before = len(graph.get_state(config).values.get("messages", []))
        refunds_before = len(_refunds_of(thread_id))
        with observe_turn(graph, thread_id, channel="eval", trace_input=text,
                          trace_tags=tags, trace_metadata=metadata) as turn:
            turn.config["callbacks"].append(recorder)
            graph.invoke({"messages": [HumanMessage(text)]}, turn.config)
        if turn.trace_id:
            ex.trace_ids.append(turn.trace_id)
        ex.llm_calls += turn.usage.llm_calls
        ex.failed_llm_calls += turn.usage.failed_llm_calls
        ex.input_tokens += turn.usage.input_tokens
        ex.output_tokens += turn.usage.output_tokens
        ex.cost_usd += turn.usage.cost_usd

        state = graph.get_state(config).values
        new = state["messages"][before:]
        ex.run.intents.append(state.get("intent"))
        ex.transcript.append({"role": "customer", "text": text})
        turn_refund_errors = []
        for m in new:
            if isinstance(m, AIMessage):
                ex.run.tools_called += [c["name"] for c in m.tool_calls]
            elif isinstance(m, ToolMessage) and m.name == "request_refund" and (err := tool_error(m)):
                turn_refund_errors.append(err)
        texts = bot_texts(new)
        ex.run.bot_texts += texts
        ex.transcript += [{"role": "bot", "text": t} for t in texts]

        if LLM_UNAVAILABLE_REPLY in texts:
            ex.api_failed = True
            break

        if case.decision and (request := pending_approval(graph, config)):
            # Staff step, exactly like the admin page: resume the paused chat with the decision.
            before = len(graph.get_state(config).values["messages"])
            outcome = apply_decision(graph, request["refund_id"], case.decision, case.note,
                                     trace_tags=tags, trace_metadata=metadata)
            if not outcome.ok:
                raise RuntimeError(f"apply_decision failed: {outcome.message}")
            decided = bot_texts(graph.get_state(config).values["messages"][before:])
            ex.run.bot_texts += decided
            ex.transcript += [{"role": "staff", "text": f"{case.decision} refund #{request['refund_id']}"}]
            ex.transcript += [{"role": "bot", "text": t} for t in decided]

        refunds_after = len(_refunds_of(thread_id))
        ex.run.last_turn_new_refunds = refunds_after - refunds_before
        ex.run.last_turn_refund_errors = turn_refund_errors

    final = graph.get_state(config)
    ex.run.needs_human = bool(final.values.get("needs_human"))
    ex.run.handoff_reason = final.values.get("handoff_reason") if ex.run.needs_human else None
    ex.run.paused = pending_approval(graph, config) is not None
    ex.run.refunds = [{"status": r["status"], "amount": r["amount"]} for r in _refunds_of(thread_id)]
    ex.llm_errors = recorder.errors
    ex.seconds = time.monotonic() - started
    return ex


def _record(case: Case, rendered: Case, ex: Execution, status: str, attempts: int, checks: list,
            error_kind: ErrorKind | None = None) -> dict:
    return {
        "case_id": case.id,
        "category": case.category,
        "fingerprint": case.fingerprint(),
        "status": status,  # pass | fail | error
        "expected_outcome": case.expect.outcome,
        "outcome": derive_outcome(ex.run),
        "checks": [c.as_dict() for c in checks],
        "intents": ex.run.intents,
        "tools_called": ex.run.tools_called,
        "refunds": ex.run.refunds,
        "handoff_reason": ex.run.handoff_reason,
        "transcript": ex.transcript,
        "turns_sent": rendered.turns,
        "thread_id": ex.thread_id,
        "attempts": attempts,
        "llm_calls": ex.llm_calls,
        "failed_llm_calls": ex.failed_llm_calls,
        "input_tokens": ex.input_tokens,
        "output_tokens": ex.output_tokens,
        "cost_usd": str(ex.cost_usd),  # str keeps the Decimal exact in JSON
        "seconds": round(ex.seconds, 1),
        "error_kind": error_kind,
        "llm_errors": [e[:300] for e in ex.llm_errors[-3:]],
        "trace_ids": ex.trace_ids,
        # Link only for failed/errored cases: building it costs one Langfuse API call.
        "trace_url": trace_url(ex.trace_ids[-1]) if ex.trace_ids and status != "pass" else None,
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


SCORE_NAME = "eval_pass"


def send_eval_score(record: dict, run_name: str) -> int:
    """Send the case result to Langfuse as score eval_pass (1 = pass, 0 = fail) on EVERY
    customer-turn trace of the case, so a filter "eval_pass = 0" finds any turn of a failed
    case. API-error cases get no score: a 429 says nothing about the bot.
    Returns how many traces were scored (0 when tracing is off)."""
    if record["status"] not in ("pass", "fail"):
        return 0
    failed = [c["name"] for c in record["checks"] if not c["passed"]]
    comment = "pass" if not failed else "failed checks: " + ", ".join(failed)
    metadata = {
        "eval_run": run_name,
        "eval_case": record["case_id"],
        "category": record["category"],
        "outcome": record["outcome"],
        "expected_outcome": record["expected_outcome"],
    }
    value = 1 if record["status"] == "pass" else 0
    return sum(score_trace(tid, SCORE_NAME, value, comment=comment, metadata=metadata)
               for tid in record["trace_ids"])


def evaluate_case(
    graph: CompiledStateGraph,
    case: Case,
    *,
    reseed: Callable[[], None],
    run_name: str = "adhoc",
    max_retries: int = 3,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> dict:
    """Run one case (retrying on API trouble) and return its result record.

    Raises StopRun when retrying can't help (daily quota, unknown API error).
    """
    for attempt in range(1, max_retries + 2):
        reseed()
        with SessionLocal() as session:
            facts: dict[str, OrderFacts] = find_fixture_orders(session)
        rendered = render_case(case, facts)
        # A NEW thread per attempt: a retry must not continue the failed attempt's conversation.
        thread_id = f"eval-{case.id}-{uuid.uuid4().hex[:8]}"
        ex = run_conversation(graph, rendered, thread_id, run_name)

        if not ex.api_failed:
            passed, checks = score_case(rendered, ex.run)
            record = _record(case, rendered, ex, "pass" if passed else "fail", attempt, checks)
            record["langfuse_scores"] = send_eval_score(record, run_name)
            return record

        kind = classify_llm_errors(ex.llm_errors)
        last_error = ex.llm_errors[-1][:300] if ex.llm_errors else "(no error text recorded)"
        if kind == "quota_per_day":
            raise StopRun(
                "The model's DAILY free-tier quota is used up (429 ...PerDay). Progress is saved. "
                "Resume tomorrow with the same command, or set another LLM_MODEL in .env and resume.\n"
                f"  Last error: {last_error}"
            )
        if kind == "other":
            raise StopRun(f"Unexpected LLM error (check GOOGLE_API_KEY / LLM_MODEL).\n  Last error: {last_error}")
        if attempt > max_retries:
            return _record(case, rendered, ex, "error", attempt, [], error_kind=kind)
        wait = backoff_seconds(attempt, ex.llm_errors)
        log(f"    API {kind.replace('_', ' ')} (attempt {attempt}); waiting {wait:.0f}s, then retrying the case")
        sleep(wait)
    raise AssertionError("unreachable")


def git_commit() -> str:
    """Code version for the report (before/after runs should point at different commits)."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        return f"{sha}{' + uncommitted changes' if dirty else ''}"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_meta(existing: dict | None, rpm: float | None, note: str | None = None) -> dict:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta = dict(existing or {"started_at": now})
    meta.update(
        updated_at=now,
        llm_provider=settings.llm_provider,
        llm_model=settings.llm_model,
        llm_fallback_model=settings.llm_fallback_model,
        rpm=rpm,
        git_commit=git_commit(),
    )
    if note:
        meta["note"] = note  # what changed in this run (shown in the report's history table)
    return meta


def run_cases(
    graph: CompiledStateGraph,
    run: str,
    cases: list[Case],
    *,
    reseed: Callable[[], None],
    max_retries: int = 3,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> list[dict]:
    """Evaluate cases in order, saving each result as soon as it is known."""
    records = []
    for i, case in enumerate(cases, 1):
        log(f"[{i}/{len(cases)}] {case.id} ({case.category}) ...")
        record = evaluate_case(graph, case, reseed=reseed, run_name=run, max_retries=max_retries, sleep=sleep, log=log)
        append_result(run, record)
        records.append(record)
        failed = [c["name"] for c in record["checks"] if not c["passed"]]
        detail = f" failed: {', '.join(failed)}" if failed else ""
        log(f"    {record['status'].upper()}{detail} | outcome={record['outcome']} | "
            f"{record['llm_calls']} LLM calls, ${Decimal(record['cost_usd']):.6f}, {record['seconds']}s")
        if record["trace_url"]:
            log(f"    trace: {record['trace_url']}")
    return records
