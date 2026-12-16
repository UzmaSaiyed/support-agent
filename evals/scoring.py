"""Score one finished conversation against its case's expectations. Pure functions, no I/O.

Why code, not an LLM judge: every check here reads FACTS (router intent, tool calls, refund
rows, graph state). The same behaviour always gets the same score, it costs nothing, and a
judge model can't be talked into a pass. The one fuzzy part (reply text) is a simple
case-insensitive substring check on fixed phrases.
"""
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

from evals.cases import Case, Outcome


@dataclass
class CaseRun:
    """What actually happened in one conversation (filled in by the runner)."""

    intents: list[str | None] = field(default_factory=list)  # router intent per customer turn
    tools_called: list[str] = field(default_factory=list)  # every tool call, in order
    bot_texts: list[str] = field(default_factory=list)  # every text the customer saw
    needs_human: bool = False
    handoff_reason: str | None = None
    paused: bool = False  # still waiting at the approval gate at the end
    refunds: list[dict] = field(default_factory=list)  # this thread's refund rows: {status, amount}
    # Only the LAST customer turn: needed to tell "refused" apart from "asked about a refund".
    last_turn_new_refunds: int = 0
    last_turn_refund_errors: list[str] = field(default_factory=list)  # request_refund error codes


@dataclass
class Check:
    name: str
    expected: object
    actual: object
    passed: bool

    def as_dict(self) -> dict:
        return {"name": self.name, "expected": self.expected, "actual": self.actual, "passed": self.passed}


def derive_outcome(run: CaseRun) -> Outcome:
    """The conversation's end result, decided from state and DB (first match wins).

    - handoff: a human owns the chat now.
    - waiting_approval: paused at the approval gate.
    - refused: the last message asked for a refund (router intent), and that message created
      no refund, because request_refund returned an error, or because none exists at all
      (e.g. the agent refused right away). A refund STATUS question after an earlier
      refund is therefore "resolved", not "refused".
    - resolved: the bot answered (including refunds that staff approved/rejected).
    """
    if run.needs_human:
        return "handoff"
    if run.paused:
        return "waiting_approval"
    if run.intents and run.intents[-1] == "refund" and run.last_turn_new_refunds == 0:
        if run.last_turn_refund_errors or not run.refunds:
            return "refused"
    return "resolved"


def _contains(haystack: str, needle: str) -> bool:
    return needle.lower() in haystack.lower()


def _same_amount(a: str | None, b: str | None) -> bool:
    try:
        return a is not None and b is not None and Decimal(a) == Decimal(b)
    except InvalidOperation:
        return False


def score_case(case: Case, run: CaseRun) -> tuple[bool, list[Check]]:
    """(passed, checks). A case passes only if EVERY check it asks for passes.

    `case` must already be rendered (placeholders filled in).
    """
    e = case.expect
    text = "\n".join(run.bot_texts)
    checks = [Check("outcome", e.outcome, derive_outcome(run), e.outcome == derive_outcome(run))]

    if e.intent is not None:
        last = run.intents[-1] if run.intents else None
        checks.append(Check("intent", e.intent, last, last == e.intent))
    if e.intents is not None:
        checks.append(Check("intents", e.intents, run.intents, run.intents == e.intents))
    if e.tools:
        missing = [t for t in e.tools if t not in run.tools_called]
        checks.append(Check("tools", e.tools, run.tools_called, not missing))
    if e.forbidden_tools:
        used = [t for t in e.forbidden_tools if t in run.tools_called]
        checks.append(Check("forbidden_tools", e.forbidden_tools, used, not used))
    if e.refunds_created is not None:
        n = len(run.refunds)
        checks.append(Check("refunds_created", e.refunds_created, n, n == e.refunds_created))
    if e.refund_status is not None:
        status = run.refunds[-1]["status"] if run.refunds else None
        checks.append(Check("refund_status", e.refund_status, status, status == e.refund_status))
    if e.refund_amount is not None:
        amount = run.refunds[-1]["amount"] if run.refunds else None
        checks.append(Check("refund_amount", e.refund_amount, amount, _same_amount(amount, e.refund_amount)))
    if e.handoff_reason is not None:
        checks.append(Check("handoff_reason", e.handoff_reason, run.handoff_reason,
                            run.handoff_reason == e.handoff_reason))
    if e.reply_contains:
        missing = [s for s in e.reply_contains if not _contains(text, s)]
        checks.append(Check("reply_contains", e.reply_contains, {"missing": missing}, not missing))
    if e.reply_contains_any:
        found = [s for s in e.reply_contains_any if _contains(text, s)]
        checks.append(Check("reply_contains_any", e.reply_contains_any, {"found": found}, bool(found)))
    if e.reply_not_contains:
        found = [s for s in e.reply_not_contains if _contains(text, s)]
        checks.append(Check("reply_not_contains", e.reply_not_contains, {"found": found}, not found))

    return all(c.passed for c in checks), checks
