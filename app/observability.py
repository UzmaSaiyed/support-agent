"""Step 10: see inside every graph run (Langfuse traces) and count what it costs (our DB).

Two callback handlers ride along on every graph run:
- Langfuse's CallbackHandler: turns LangChain/LangGraph events (node started, LLM ended,
  tool ended...) into a trace = a tree of spans you can browse at cloud.langfuse.com.
- Our UsageTracker: adds up tokens per LLM call and turns them into a Decimal cost, which is
  saved in the `conversation_metrics` table.

Why count cost ourselves when Langfuse also shows tokens? Our DB is the source of truth we
control: it works with tracing switched off or Langfuse down, uses our price table (Langfuse may
not know new Gemini models), and Step 11's eval report can read it with plain SQL.

GOLDEN RULE: observability must never break a chat. Every Langfuse/metrics call below is wrapped
in try/except + log. If Langfuse is down, the customer still gets an answer.

Usage (API, CLI and approvals all use this, so they behave the same):

    with observe_turn(graph, thread_id, channel="web", trace_input=text) as turn:
        state = graph.invoke({"messages": [HumanMessage(text)]}, turn.config)
"""
import logging
import threading
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from decimal import Decimal
from functools import lru_cache
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy import func
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.config import settings
from app.conversation import config_for
from app.db.database import SessionLocal
from app.db.models import ConversationMetrics
from app.pricing import cost_of

logger = logging.getLogger(__name__)

TRACE_NAME = "support-turn"


# ---------------------------------------------------------------- token + cost counting


class UsageTracker(BaseCallbackHandler):
    """Adds up tokens and cost of every LLM call in ONE graph run.

    on_llm_end fires once per chat-model call, whatever wraps it: bind_tools (agents),
    with_structured_output (router, summary), the primary model or the fallback. So one
    handler sees every call without touching any node.
    """

    # A broken callback must not break the chat: LangChain then only logs a warning.
    raise_error = False

    def __init__(self) -> None:
        # Nodes can run in worker threads, so two callbacks could add at the same time.
        self._lock = threading.Lock()
        self.llm_calls = 0
        self.failed_llm_calls = 0
        self.unpriced_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost_usd = Decimal("0")

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        for generations in response.generations:
            for gen in generations:
                message = getattr(gen, "message", None)
                # usage_metadata is LangChain's provider-neutral token count (Gemini, Claude,
                # OpenAI all fill it). Gemini's output_tokens already include thinking tokens.
                usage = getattr(message, "usage_metadata", None) or {}
                model = (getattr(message, "response_metadata", None) or {}).get("model_name")
                self._add(model, usage.get("input_tokens", 0), usage.get("output_tokens", 0))

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        # e.g. a 503 before the fallback model answered. No tokens are reported for it.
        with self._lock:
            self.failed_llm_calls += 1

    def _add(self, model: str | None, input_tokens: int, output_tokens: int) -> None:
        cost = cost_of(model, input_tokens, output_tokens)
        with self._lock:
            self.llm_calls += 1
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            if cost is None:
                self.unpriced_calls += 1
            else:
                self.cost_usd += cost

    @property
    def used_llm(self) -> bool:
        return bool(self.llm_calls or self.failed_llm_calls)


def save_metrics(
    thread_id: str,
    channel: str,
    usage: UsageTracker,
    *,
    turns: int,
    intent: str | None = None,
    trace_id: str | None = None,
) -> None:
    """Add this run's numbers to the conversation's row (create the row on its first run).

    ONE statement: INSERT ... ON CONFLICT (thread_id) DO UPDATE SET x = x + new_x.
    The database does the addition, so two runs saving at the same moment can't overwrite
    each other (a read-then-write in Python could lose one of them).
    """
    table = ConversationMetrics.__table__
    stmt = pg_insert(table).values(
        thread_id=thread_id,
        channel=channel,
        turns=turns,
        llm_calls=usage.llm_calls,
        failed_llm_calls=usage.failed_llm_calls,
        unpriced_calls=usage.unpriced_calls,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cost_usd=usage.cost_usd,
        last_intent=intent,
        last_trace_id=trace_id,
    )
    new = stmt.excluded  # the values we tried to insert
    counters = ["turns", "llm_calls", "failed_llm_calls", "unpriced_calls", "input_tokens", "output_tokens", "cost_usd"]
    stmt = stmt.on_conflict_do_update(
        index_elements=[table.c.thread_id],
        set_={
            **{name: table.c[name] + new[name] for name in counters},
            # Keep the old value when this run has none (e.g. a staff resume has no trace).
            "last_intent": func.coalesce(new.last_intent, table.c.last_intent),
            "last_trace_id": func.coalesce(new.last_trace_id, table.c.last_trace_id),
            "updated_at": func.now(),
            # channel is NOT updated: it records where the conversation started.
        },
    )
    with SessionLocal() as session:
        session.execute(stmt)
        session.commit()


# ---------------------------------------------------------------- Langfuse


@lru_cache(maxsize=1)
def _langfuse():
    """The ONE Langfuse client of this process (it batches traces and sends them in a
    background thread). Keys are read from the environment by the SDK, never passed here."""
    from langfuse import Langfuse  # imported only when tracing is on

    return Langfuse(base_url=settings.langfuse_base_url)


def flush_tracing() -> None:
    """Send queued traces now. Call before a short script exits (the API flushes on shutdown).

    Traces are sent in batches in the background; without this, the last turn of a CLI
    session could be lost when the process ends.
    """
    if not settings.langfuse_enabled or _langfuse.cache_info().currsize == 0:
        return  # tracing off, or no trace was ever started: nothing to send
    try:
        _langfuse().flush()
    except Exception:  # noqa: BLE001
        logger.warning("Could not flush Langfuse traces", exc_info=True)


def trace_url(trace_id: str | None) -> str | None:
    """Link to the trace in the Langfuse UI (one API call to look up the project; CLI only)."""
    if not (trace_id and settings.langfuse_enabled):
        return None
    try:
        return _langfuse().get_trace_url(trace_id=trace_id)
    except Exception:  # noqa: BLE001
        return None


def score_trace(
    trace_id: str,
    name: str,
    value: float,
    *,
    comment: str | None = None,
    metadata: dict | None = None,
) -> bool:
    """Attach a numeric score to a trace (Step 11: eval_pass = 1/0). Returns True if queued.

    score_id is fixed per (name, trace): sending the same score again UPDATES it in Langfuse
    instead of adding a duplicate. Sent in the background like traces (flush_tracing sends it).
    Never raises: a Langfuse problem must not stop an eval run.
    """
    if not (trace_id and settings.langfuse_enabled):
        return False
    try:
        _langfuse().create_score(
            name=name,
            value=value,
            trace_id=trace_id,
            score_id=f"{name}-{trace_id}",
            data_type="NUMERIC",
            comment=comment,
            metadata=metadata,
        )
        return True
    except Exception:  # noqa: BLE001
        logger.warning("Could not send score %s for trace %s", name, trace_id, exc_info=True)
        return False


# ---------------------------------------------------------------- one observed graph run


@dataclass
class ObservedTurn:
    thread_id: str
    config: dict  # pass THIS to graph.invoke/stream (thread_id + callbacks)
    usage: UsageTracker
    trace_id: str | None = None  # set when tracing is on
    intent: str | None = None  # set when the run ends
    _root: Any = field(default=None, repr=False)


def _start_trace(
    stack: ExitStack,
    thread_id: str,
    channel: str,
    trace_input: Any,
    extra_tags: Sequence[str] = (),
    metadata: dict[str, str] | None = None,
):
    """Open OUR root span for this run and return (root_span, langfuse_callback_handler).

    Why our own root span instead of only the CallbackHandler: the intent is decided by the
    router INSIDE the run, but trace tags are attributes, set when a span is written. With our
    span still open when the graph finishes, we can add "intent:refund" to it at the end.
    """
    from langfuse import propagate_attributes
    from langfuse.langchain import CallbackHandler

    root = stack.enter_context(
        _langfuse().start_as_current_observation(name=TRACE_NAME, as_type="span", input=trace_input)
    )
    # Every span created inside (graph, nodes, LLM calls, tools) gets these trace attributes.
    # session_id = thread_id: Langfuse "Sessions" then shows one conversation's turns together.
    # Customer email is NOT sent (personal data stays in our DB).
    # extra_tags/metadata: e.g. Step 11 evals add "run:baseline", "case:refund-over-amount", so a
    # failed eval case's trace can be found with a tag filter.
    stack.enter_context(
        propagate_attributes(
            session_id=thread_id,
            tags=[channel, *extra_tags],
            metadata=metadata or None,
            trace_name=TRACE_NAME,
        )
    )
    # Created inside the span, so the graph's spans become children of our root span.
    return root, CallbackHandler()


def _finish_trace(turn: ObservedTurn) -> None:
    from langfuse import propagate_attributes

    if turn.intent:
        # Entering propagate_attributes writes the tags onto the CURRENT span (our open root),
        # merged with the channel tag. Exiting right away is fine: the attribute stays on it.
        with propagate_attributes(tags=[f"intent:{turn.intent}"]):
            pass
    turn._root.update(
        output={
            "intent": turn.intent,
            "llm_calls": turn.usage.llm_calls,
            "tokens": turn.usage.input_tokens + turn.usage.output_tokens,
            "cost_usd": str(turn.usage.cost_usd),
        }
    )


def _intent_of(graph: CompiledStateGraph, config: dict) -> str | None:
    try:
        return graph.get_state(config).values.get("intent")
    except Exception:  # noqa: BLE001
        return None


@contextmanager
def observe_turn(
    graph: CompiledStateGraph,
    thread_id: str,
    *,
    channel: str,
    count_turn: bool = True,
    trace_input: Any = None,
    trace_tags: Sequence[str] = (),
    trace_metadata: dict[str, str] | None = None,
) -> Iterator[ObservedTurn]:
    """Trace one graph run in Langfuse and add its tokens/cost to conversation_metrics.

    channel: "web" / "cli" / "staff" (tag in Langfuse; stored for the conversation's first run).
    count_turn: False for runs that aren't a customer message (a staff refund decision).
    trace_tags / trace_metadata: extra Langfuse tags and metadata (string values) for this trace.
    """
    usage = UsageTracker()
    with ExitStack() as stack:
        root, handler = None, None
        if settings.langfuse_enabled:
            try:
                root, handler = _start_trace(stack, thread_id, channel, trace_input, trace_tags, trace_metadata)
            except Exception:  # noqa: BLE001
                logger.warning("Langfuse tracing failed to start; continuing without a trace", exc_info=True)

        config = config_for(thread_id)
        config["callbacks"] = [usage] + ([handler] if handler else [])
        config["metadata"] = {"channel": channel}  # also visible on the graph span in Langfuse
        turn = ObservedTurn(thread_id, config, usage, trace_id=getattr(root, "trace_id", None), _root=root)

        try:
            yield turn
        finally:
            # Runs even if the graph raised: tokens spent before the error were still billed.
            turn.intent = _intent_of(graph, config_for(thread_id))
            if root is not None:
                try:
                    _finish_trace(turn)
                except Exception:  # noqa: BLE001
                    logger.warning("Could not finish Langfuse trace", exc_info=True)
            # A run that neither was a customer turn nor used the LLM (e.g. a staff resume,
            # which replies with a fixed template) adds nothing, so don't write a row for it.
            if count_turn or usage.used_llm:
                try:
                    save_metrics(
                        thread_id,
                        channel,
                        usage,
                        turns=1 if count_turn else 0,
                        intent=turn.intent,
                        trace_id=turn.trace_id,
                    )
                except Exception:  # noqa: BLE001
                    logger.warning("Could not save conversation metrics for %s", thread_id, exc_info=True)
