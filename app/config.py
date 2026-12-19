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
    # Step 11: max LLM requests per minute PER MODEL (client-side pacing). Empty = no limit.
    # Free API tiers allow only a few requests per minute; pacing ourselves avoids 429 errors
    # instead of hitting them and retrying. The eval runner sets it from --rpm.
    llm_requests_per_minute: float | None
    # Step 7: where the MCP tool server listens. The server binds to this host/port and the
    # agents connect to it. Keep it on 127.0.0.1: the server has no login of its own.
    mcp_server_url: str
    # Step 8 (API). A chat session lives in Redis this long after the customer's LAST message.
    session_ttl_seconds: int
    # Messages per minute per session before the API answers 429 Too Many Requests.
    rate_limit_per_minute: int
    # Step 13: messages per minute from ONE IP address (all its sessions together). A new
    # session is free to make, an IP isn't; this is what protects a public server.
    rate_limit_per_ip_per_minute: int
    # Staff endpoints (approve refunds, close tickets) need header X-Admin-Key with this value.
    # Empty = staff endpoints are switched off (fail closed: no key never means "open to all").
    admin_api_key: str | None
    # Step 9: web pages (origins) allowed to call the API from a browser. Never "*": staff
    # endpoints take a key header, and only our own frontend should be able to send it.
    cors_origins: list[str]
    # Step 10: send traces to Langfuse? True only when both keys are set AND
    # LANGFUSE_TRACING_ENABLED isn't "false". No keys = the bot works, just without traces.
    langfuse_enabled: bool
    # Langfuse server. The SDK docs call it LANGFUSE_BASE_URL; older docs say LANGFUSE_HOST.
    langfuse_base_url: str


def _flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if not value:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _csv(name: str, default: str) -> list[str]:
    # "a, b,," -> ["a", "b"]: one env var can hold several origins (dev + deployed site).
    return [part.strip() for part in os.getenv(name, default).split(",") if part.strip()]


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
    llm_requests_per_minute=float(r) if (r := _optional("LLM_REQUESTS_PER_MINUTE")) else None,
    mcp_server_url=os.getenv("MCP_SERVER_URL", "http://127.0.0.1:8765/mcp"),
    session_ttl_seconds=int(os.getenv("SESSION_TTL_SECONDS") or 1800),  # 30 minutes
    rate_limit_per_minute=int(os.getenv("RATE_LIMIT_PER_MINUTE") or 20),
    rate_limit_per_ip_per_minute=int(os.getenv("RATE_LIMIT_PER_IP_PER_MINUTE") or 30),
    admin_api_key=_optional("ADMIN_API_KEY"),
    # 5173 = Vite's dev server port.
    cors_origins=_csv("CORS_ORIGINS", "http://localhost:5173"),
    langfuse_enabled=bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))
    and _flag("LANGFUSE_TRACING_ENABLED", True),
    langfuse_base_url=os.getenv("LANGFUSE_BASE_URL") or os.getenv("LANGFUSE_HOST") or "https://cloud.langfuse.com",
)

# API keys are NOT stored in Settings on purpose. Each provider package reads its own
# key from the environment (GOOGLE_API_KEY, ANTHROPIC_API_KEY, LANGFUSE_SECRET_KEY, ...), and load_dotenv()
# above has already put .env into the environment. Fewer copies of a secret = fewer leaks.
