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


def _require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        # Fail fast with a helpful message instead of a confusing DB error later.
        raise RuntimeError(f"Missing environment variable {name}. Copy .env.example to .env.")
    return value


settings = Settings(
    database_url=_require("DATABASE_URL"),
    redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
)
