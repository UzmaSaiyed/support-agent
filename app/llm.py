"""The ONE place that creates chat models.

Every agent gets its model from here instead of building its own, so switching from
Gemini to Claude/OpenAI/Groq is a .env change, not a code change.
"""
import logging
from collections.abc import Callable, Sequence
from functools import lru_cache

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from app.config import settings

logger = logging.getLogger(__name__)

# Gemini (google-genai) treats this as TOTAL attempts, including the first call:
# 1 = no retry at all (that was the Step 3 bug), 2 = first call + one retry after ~1 s.
# The SDK retries only retryable codes (408, 429, 500, 502, 503, 504). Note that other
# providers count RETRIES (anthropic/openai: 2 = up to 3 calls). Check when switching provider.
MAX_ATTEMPTS = 2


def make_rate_limiter(requests_per_minute: float | None) -> InMemoryRateLimiter | None:
    """Client-side pacing (Step 11): at most N requests per minute for ONE model.

    InMemoryRateLimiter is a token bucket: a "permit" is added every 60/N seconds, and each
    request waits until it can take one. max_bucket_size=1 means no bursts: requests are
    spread evenly, which is what per-minute API quotas want. "In memory" = per process; two
    processes (API + eval run) each get their own bucket.
    """
    if not requests_per_minute:
        return None
    return InMemoryRateLimiter(
        requests_per_second=requests_per_minute / 60,
        check_every_n_seconds=0.1,
        max_bucket_size=1,
    )


@lru_cache(maxsize=4)
def get_chat_model(model_name: str | None = None) -> BaseChatModel:
    """One chat model. Cached, so each model's client is created once per process."""
    kwargs = {}
    if settings.llm_temperature is not None:
        # 0 = least random: a support bot should pick tool arguments carefully, not creatively.
        # Optional because some models (Gemini 3.x) ignore it and print a warning.
        kwargs["temperature"] = settings.llm_temperature
    if limiter := make_rate_limiter(settings.llm_requests_per_minute):
        # One limiter PER MODEL (this function is cached per model name): free-tier quotas are
        # counted per model, so the fallback model has its own budget.
        kwargs["rate_limiter"] = limiter

    # init_chat_model picks the right class (ChatGoogleGenerativeAI, ChatAnthropic, ...)
    # from the provider name.
    return init_chat_model(
        model=model_name or settings.llm_model,
        model_provider=settings.llm_provider,
        # One quick retry for short glitches (see MAX_ATTEMPTS). More retries just make the
        # customer wait when the model is overloaded; the fallback model is the better plan.
        max_retries=MAX_ATTEMPTS,
        timeout=60,
        **kwargs,
    )


def _logged(runnable: Runnable, model_name: str) -> Runnable:
    """Log every failed call of this model.

    Why: when BOTH models fail, with_fallbacks re-raises only the PRIMARY's error, so the
    fallback's error would be invisible. With this, each failure gets its own log line.
    """

    def on_error(run) -> None:
        logger.warning("LLM call to %s failed: %s", model_name, str(run.error).splitlines()[-1][:300])

    return runnable.with_listeners(on_error=on_error)


def _with_fallback(make: Callable[[BaseChatModel], Runnable]) -> Runnable:
    """make(model) -> runnable (tools bound / structured output), for primary + fallback."""
    primary = _logged(make(get_chat_model()), settings.llm_model)
    if not settings.llm_fallback_model:
        return primary
    fallback = _logged(make(get_chat_model(settings.llm_fallback_model)), settings.llm_fallback_model)
    # Any exception (503, timeout, ...) on the primary -> try the fallback. If that fails
    # too, the primary's error is raised; the graph nodes turn it into a polite reply.
    return primary.with_fallbacks([fallback])


def get_model_with_tools(tools: Sequence[BaseTool]) -> Runnable:
    """Primary model with these tools, falling back to a second model if it errors.

    Why a fallback: hosted models sometimes return "503 high demand" / "504 timeout".
    Trying a second model is better than showing the customer an error.

    Tools are bound to EACH model before adding the fallback, because the object that
    with_fallbacks() returns has no bind_tools() of its own.
    """
    return _with_fallback(lambda model: model.bind_tools(tools))


def get_structured_model(schema: type[BaseModel]) -> Runnable:
    """Model that must answer as an instance of `schema` (a Pydantic class), with fallback.

    with_structured_output sends the schema to the model and parses the reply into the
    Pydantic class, so our code gets e.g. RouteDecision(intent="refund"), not free text.
    Same rule as tools: apply it to each model BEFORE adding the fallback.
    """
    return _with_fallback(lambda model: model.with_structured_output(schema))
