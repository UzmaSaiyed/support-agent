"""Application settings, read once from the environment (.env file in development).

Keeping all settings in one place means no other module calls os.getenv directly,
and secrets never appear in code.
"""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

# Reads .env from the current working directory (project root when using `python -m`).
# Real environment variables win over .env, which is what we want in CI / Docker.
load_dotenv()


@dataclass(frozen=True)
class Settings:
    database_url: str
    redis_url: str
    # Which LLM to use. Switching provider = change LLM_PROVIDER/LLM_MODEL in .env (+ install
    # that provider's package and set its API key). No code changes.
    # Provider names are LangChain's: google_genai, anthropic, openai, groq.
    llm_provider: str
    llm_model: str
    # Used when the main model errors (e.g. "503 high demand"). Empty = no fallback.
    llm_fallback_model: str | None
    # Empty = don't send temperature (Gemini 3.x ignores it). Set 0 for other providers.
    llm_temperature: float | None
    # Step 7: where the MCP tool server listens. The server binds to this host/port and the
    # agents connect to it. Keep it on 127.0.0.1: the server has no login of its own.
    mcp_server_url: str


def _optional(name: str) -> str | None:
    # Treat "LLM_TEMPERATURE=" (empty) the same as not set.
    return os.getenv(name) or None


def _require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        # Fail fast with a helpful message instead of a confusing DB error later.
        raise RuntimeError(f"Missing environment variable {name}. Copy .env.example to .env.")
    return value


settings = Settings(
    database_url=_require("DATABASE_URL"),
    redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
    llm_provider=os.getenv("LLM_PROVIDER", "google_genai"),
    # Defaults chosen by testing on 2026-12-11: gemini-2.5-* give 404 ("no longer available
    # to new users"); 3.8-flash was often overloaded (503/504); 3.5-flash-lite and
    # 3.1-flash-lite answered reliably. A fallback should be a DIFFERENT model, so one
    # model being overloaded doesn't take both down.
    llm_model=os.getenv("LLM_MODEL", "gemini-3.5-flash-lite"),
    llm_fallback_model=os.getenv("LLM_FALLBACK_MODEL", "gemini-3.1-flash-lite") or None,
    llm_temperature=float(t) if (t := _optional("LLM_TEMPERATURE")) else None,
    mcp_server_url=os.getenv("MCP_SERVER_URL", "http://127.0.0.1:8765/mcp"),
)

# API keys are NOT stored in Settings on purpose. Each provider package reads its own
# key from the environment (GOOGLE_API_KEY, ANTHROPIC_API_KEY, ...), and load_dotenv()
# above has already put .env into the environment. Fewer copies of a secret = fewer leaks.
