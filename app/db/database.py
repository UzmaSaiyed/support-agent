"""Database connection setup (SQLAlchemy 2.x + psycopg 3)."""
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.config import settings

# The engine owns a connection pool. Create it once per process and reuse it.
# pool_pre_ping checks a connection before use, so a restarted DB doesn't cause errors.
engine = create_engine(settings.database_url, pool_pre_ping=True)

# A factory for Session objects. Each unit of work (one tool call, one request)
# should open its own short-lived session: `with SessionLocal() as session: ...`
# expire_on_commit=False keeps loaded attributes readable after commit.
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


class Base(DeclarativeBase):
    """All ORM models inherit from this. Base.metadata knows every table."""
