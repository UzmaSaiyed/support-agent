"""Helpers shared by pytest (tests/conftest.py) and the eval runner (evals/run_evals.py).

Both need a SEPARATE database and their OWN MCP tool server, set up BEFORE `app` is imported
(app/config.py reads DATABASE_URL once, on import). So this module must never import `app`.
"""
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg import sql
from sqlalchemy import make_url

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def sibling_database_url(env_var: str, suffix: str) -> str:
    """`env_var` if set, else DATABASE_URL with `suffix` added to the db name (shopdb -> shopdb_test)."""
    load_dotenv()
    if url := os.getenv(env_var):
        return url
    dev = make_url(os.environ["DATABASE_URL"])
    return dev.set(database=f"{dev.database}{suffix}").render_as_string(hide_password=False)


def create_database_if_missing(url: str) -> None:
    """CREATE DATABASE once, so the test/eval database needs no manual setup.

    CREATE DATABASE can't run inside a transaction, so we use a plain psycopg connection
    in autocommit mode, to the server's built-in "postgres" database.
    """
    u = make_url(url)
    admin = u.set(drivername="postgresql", database="postgres").render_as_string(hide_password=False)
    with psycopg.connect(admin, autocommit=True) as conn:
        exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (u.database,)).fetchone()
        if not exists:
            # sql.Identifier quotes the name safely (no string formatting into SQL).
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(u.database)))


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_mcp_server(port: int) -> subprocess.Popen:
    """Start `python -m app.mcp_server` on this port and wait until it accepts connections.

    The child inherits os.environ, so it uses whatever DATABASE_URL the caller set (test or
    eval database), never the dev one.
    """
    env = {**os.environ, "MCP_SERVER_URL": f"http://127.0.0.1:{port}/mcp"}
    proc = subprocess.Popen(
        [sys.executable, "-m", "app.mcp_server"],
        cwd=PROJECT_ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("MCP server exited during startup (run python -m app.mcp_server to see why)")
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
            return proc
        except OSError:
            time.sleep(0.2)
    proc.kill()
    raise RuntimeError("MCP server did not start within 30 s")
