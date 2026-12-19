"""The FastAPI app.

Run (needs the MCP tool server running in another terminal: python -m app.mcp_server):
    uvicorn app.api.main:app --reload --port 8000
Swagger UI (try every endpoint in the browser): http://localhost:8000/docs
"""
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import anyio
import redis
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph.state import CompiledStateGraph
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.api import routes_admin, routes_chat
from app.api.sessions import SessionStore
from app.config import settings
from app.graph.builder import psycopg_url, build_graph
from app.observability import flush_tracing

logger = logging.getLogger(__name__)

GraphFactory = Callable[[PostgresSaver], CompiledStateGraph]


def create_app(build_graph_fn: GraphFactory | None = None, sessions: SessionStore | None = None) -> FastAPI:
    """Build the app. Tests pass a graph factory with fake models and a SessionStore with a
    tiny TTL/limit; production uses the real ones (from .env)."""
    build_graph_fn = build_graph_fn or build_graph

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Runs ONCE at startup (before the first request) and once at shutdown (after `yield`).
        # Expensive things are made here, not per request: the DB pool, the graph (which
        # loads tools from the MCP server), the Redis client.

        # A pool keeps a few Postgres connections open and lends one to each request. The CLI
        # used ONE connection (from_conn_string); a server handles requests in parallel, and
        # one psycopg connection can't run two queries at the same time.
        # The kwargs are what PostgresSaver needs on every connection (same as from_conn_string):
        # autocommit (each checkpoint write is saved at once), prepare_threshold=0 (no
        # server-side prepared statements, which break behind poolers), dict rows.
        pool = ConnectionPool(
            psycopg_url(settings.database_url),
            min_size=1,
            max_size=10,
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            open=True,
        )
        try:
            checkpointer = PostgresSaver(pool)
            # Both calls below are SYNC and slow-ish. Lifespan runs ON the event loop, and
            # build_graph loads the MCP tools with asyncio.run(), which refuses to run inside
            # a running loop. to_thread runs them in a worker thread (no loop there).
            # If the MCP server is down this raises MCPServerUnavailable with a clear message,
            # and uvicorn refuses to start (better than starting and failing every chat).
            def setup_graph() -> CompiledStateGraph:
                checkpointer.setup()  # creates/migrates the checkpoint tables; safe every time
                return build_graph_fn(checkpointer)

            app.state.graph = await anyio.to_thread.run_sync(setup_graph)
            # decode_responses=True: Redis gives back str, not bytes.
            app.state.sessions = sessions or SessionStore(
                redis.Redis.from_url(settings.redis_url, decode_responses=True),
                ttl_seconds=settings.session_ttl_seconds,
                rate_limit_per_minute=settings.rate_limit_per_minute,
                ip_rate_limit_per_minute=settings.rate_limit_per_ip_per_minute,
            )
            yield
        finally:
            # Step 10: traces are sent in background batches; send the last ones before exit.
            flush_tracing()
            pool.close()

    app = FastAPI(
        title="Support bot API",
        description="Customer chat + staff endpoints (refund approvals, handoff tickets).",
        version="0.10.0",
        lifespan=lifespan,
    )
    # CORS: the React app (http://localhost:5173) is a DIFFERENT origin than the API (:8000),
    # so the browser blocks its requests unless the API says "this origin is allowed".
    # Before a JSON POST or a request with X-Admin-Key, the browser sends an OPTIONS
    # "preflight"; this middleware answers it. Only the methods/headers we really use are
    # allowed. CORS is a BROWSER rule, not security: curl ignores it, so the admin key check
    # stays the real protection.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-Admin-Key"],
    )
    app.include_router(routes_chat.router)
    app.include_router(routes_admin.router)

    @app.exception_handler(redis.RedisError)
    async def redis_down(_request: Request, exc: redis.RedisError) -> JSONResponse:
        # Without Redis we can't find the session or apply the rate limit. Refuse politely
        # (503 = try again later) instead of a 500 with a stack trace.
        logger.error("Redis error: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": "Chat is temporarily unavailable. Please try again in a moment."},
        )

    @app.get("/health", tags=["meta"])
    def health() -> dict:
        return {"ok": True}

    return app


# `uvicorn app.api.main:app` imports this module and serves this object.
app = create_app()
