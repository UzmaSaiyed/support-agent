"""Tell API trouble (429 rate limits, 503 overload) apart from real bot failures.

The graph nodes CATCH model errors and reply LLM_UNAVAILABLE_REPLY ("please try again"),
which is right for customers. But for an eval it means a 429 looks like a bad answer. So the
runner records every failed LLM call (ErrorRecorder) and, when a turn ended in that reply,
uses classify_llm_errors() to decide: wait and retry the case, or stop the run.

Gemini's 429 text (google-genai APIError: "429 RESOURCE_EXHAUSTED. {details}") contains:
- a quotaId such as "GenerateRequestsPerMinutePerProjectPerModel-FreeTier" or "...PerDay...";
- the wait it wants: "Please retry in 37.5s" and/or "'retryDelay': '37s'".
"""
import re
import threading
from typing import Any, Literal

from langchain_core.callbacks import BaseCallbackHandler

ErrorKind = Literal["quota_per_day", "rate_limited", "overloaded", "other"]

_RATE_LIMIT_RE = re.compile(r"\b429\b|RESOURCE_EXHAUSTED|rate.?limit|quota", re.IGNORECASE)
_OVERLOAD_RE = re.compile(
    r"\b(500|502|503|504)\b|UNAVAILABLE|overloaded|high demand|DEADLINE_EXCEEDED|timed? ?out|timeout",
    re.IGNORECASE,
)
_RETRY_RES = (
    re.compile(r"retry in\s+([\d.]+)\s*s", re.IGNORECASE),
    re.compile(r"retryDelay['\"]?\s*[:=]\s*['\"]?([\d.]+)s", re.IGNORECASE),
)
# Worst first: one per-day error means retrying today is pointless.
_SEVERITY: tuple[ErrorKind, ...] = ("quota_per_day", "other", "rate_limited", "overloaded")


class ErrorRecorder(BaseCallbackHandler):
    """Callback that keeps the text of every failed LLM call (primary or fallback)."""

    raise_error = False  # a broken recorder must not break the conversation

    def __init__(self) -> None:
        self._lock = threading.Lock()  # nodes may run in worker threads
        self.errors: list[str] = []

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        with self._lock:
            self.errors.append(f"{type(error).__name__}: {error}"[:2000])


def classify_error(text: str) -> ErrorKind:
    if _RATE_LIMIT_RE.search(text):
        return "quota_per_day" if "perday" in text.lower() else "rate_limited"
    if _OVERLOAD_RE.search(text):
        return "overloaded"
    return "other"


def classify_llm_errors(errors: list[str]) -> ErrorKind:
    """The worst kind among the recorded errors. No recorded error (the reply was still
    "please try again") is treated as a passing overload: retry."""
    kinds = {classify_error(e) for e in errors}
    for kind in _SEVERITY:
        if kind in kinds:
            return kind
    return "overloaded"


def retry_delay_seconds(errors: list[str]) -> float | None:
    """The longest wait the API asked for, or None if it didn't say."""
    delays = [float(m.group(1)) for e in errors for rx in _RETRY_RES for m in rx.finditer(e)]
    return max(delays) if delays else None


def backoff_seconds(attempt: int, errors: list[str], base: float = 20, cap: float = 300) -> float:
    """How long to wait before attempt number `attempt + 1`.

    The API's own retryDelay wins (+2 s margin). Otherwise exponential backoff: 20, 40, 80 s.
    Exponential = each failure waits longer, so we stop hammering an API that is struggling.
    """
    asked = retry_delay_seconds(errors)
    wait = asked + 2 if asked is not None else base * 2 ** (attempt - 1)
    return min(wait, cap)
