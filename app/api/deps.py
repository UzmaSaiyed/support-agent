"""FastAPI dependencies: things an endpoint ASKS for instead of creating itself.

An endpoint writes `graph = Depends(get_graph)` and FastAPI hands it the one graph built at
startup. Tests build the app with fake models instead, and the endpoints don't change.
"""
import secrets

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader
from langgraph.graph.state import CompiledStateGraph

from app.api.sessions import SessionStore
from app.config import settings


def get_graph(request: Request) -> CompiledStateGraph:
    return request.app.state.graph


def get_sessions(request: Request) -> SessionStore:
    return request.app.state.sessions


# APIKeyHeader also adds an "Authorize" button to Swagger, so you can paste the key once.
# auto_error=False: we raise our own clear 401 instead of FastAPI's generic one.
_admin_header = APIKeyHeader(name="X-Admin-Key", auto_error=False)


def require_admin(key: str | None = Depends(_admin_header)) -> None:
    """Staff-only endpoints. Anyone who could call them could approve refunds."""
    if not settings.admin_api_key:
        # Fail CLOSED: a missing setting must never mean "no password needed".
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Staff endpoints are disabled: set ADMIN_API_KEY.")
    # compare_digest takes the same time whether the first or the last character is wrong,
    # so an attacker can't guess the key one character at a time by timing the answers.
    if key is None or not secrets.compare_digest(key, settings.admin_api_key):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or wrong X-Admin-Key header.")
