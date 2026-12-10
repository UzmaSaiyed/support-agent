"""The ONE place that creates chat models.

Every agent gets its model from here instead of building its own, so switching from
Gemini to Claude/OpenAI/Groq is a .env change, not a code change.
"""
from collections.abc import Sequence
from functools import lru_cache

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from app.config import settings


@lru_cache(maxsize=4)
def get_chat_model(model_name: str | None = None) -> BaseChatModel:
    """One chat model. Cached, so each model's client is created once per process."""
    kwargs = {}
    if settings.llm_temperature is not None:
        # 0 = least random: a support bot should pick tool arguments carefully, not creatively.
        # Optional because some models (Gemini 3.x) ignore it and print a warning.
        kwargs["temperature"] = settings.llm_temperature

    # init_chat_model picks the right class (ChatGoogleGenerativeAI, ChatAnthropic, ...)
    # from the provider name.
    return init_chat_model(
        model=model_name or settings.llm_model,
        model_provider=settings.llm_provider,
        # One quick retry for short glitches. More retries just make the customer wait
        # when the model is overloaded; the fallback model is the better plan for that.
        max_retries=1,
        timeout=60,
        **kwargs,
    )


def get_model_with_tools(tools: Sequence[BaseTool]) -> Runnable:
    """Primary model with these tools, falling back to a second model if it errors.

    Why a fallback: hosted models sometimes return "503 high demand" / "504 timeout".
    Trying a second model is better than showing the customer an error.

    Tools are bound to EACH model before adding the fallback, because the object that
    with_fallbacks() returns has no bind_tools() of its own.
    """
    primary = get_chat_model().bind_tools(tools)
    if not settings.llm_fallback_model:
        return primary
    fallback = get_chat_model(settings.llm_fallback_model).bind_tools(tools)
    return primary.with_fallbacks([fallback])


def get_structured_model(schema: type[BaseModel]) -> Runnable:
    """Model that must answer as an instance of `schema` (a Pydantic class), with fallback.

    with_structured_output sends the schema to the model and parses the reply into the
    Pydantic class, so our code gets e.g. RouteDecision(intent="refund"), not free text.
    Same rule as tools: apply it to each model BEFORE adding the fallback.
    """
    primary = get_chat_model().with_structured_output(schema)
    if not settings.llm_fallback_model:
        return primary
    fallback = get_chat_model(settings.llm_fallback_model).with_structured_output(schema)
    return primary.with_fallbacks([fallback])
