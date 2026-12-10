# Progress

| Step | Status | Notes |
|---|---|---|
| 1. Setup + database | done (2026-12-11) | Postgres 16 + Redis 7 in Docker, 30 seeded orders, deterministic |
| 2. Tool functions | done (2026-12-11) | 4 tools in `app/tools/`, 31 tests incl. concurrency |
| 3. LLM + order agent | not started | |
| 4. Router + LangGraph + checkpointing | not started | |
| 5. Refund agent + approval gate | not started | |
| 6. Human handoff | not started | |
| 7. MCP server + allow-lists | not started | |
| 8. FastAPI + Redis | not started | |
| 9. React frontend | not started | |
| 10. Tracing + cost | not started | |
| 11. Evaluation | not started | |
| 12. Polish | not started | |

## Notes for later steps
(Claude adds important decisions here: LLM provider, versions, gotchas.)

### From Step 1
- Pinned: sqlalchemy 2.1.10 (2.0-style API: `Mapped`, `mapped_column`, `select()`), psycopg[binary] 3.3.10,
  python-dotenv 1.2.4, pytest 9.2.0. Python 3.12.4, venv in `.venv`.
- Ports: Postgres 5432, Redis 6379 (both were free). DB URL uses `postgresql+psycopg://`.
- Docker Desktop is installed per-user at `%LOCALAPPDATA%\Programs\DockerDesktop` and must be running
  before `docker compose up -d`.
- Seed dates are anchored to today's midnight UTC, so the same day gives identical data, but the
  absolute dates shift day to day. Tests must use relative checks (e.g. "older than 30 days"), not fixed dates.
- Seed prints example orders per case. As of 2026-12-11: delivered within 30 days ORD-1008/1009/1011,
  delivered over 30 days ORD-1001/1003/1004, shipped ORD-1026/1027/1028, cancelled ORD-1002/1010/1021.
  No `placed` orders exist (fine: "not delivered" tests use shipped/cancelled). Step 2 tests should pick
  orders by querying for the case, not hard-code ids, because ids near the 30-day boundary can change role
  from one day to the next.
- Order/refund status are VARCHAR + CHECK constraints (not native PG enums), so the DB rejects bad values.
- `Refund.idempotency_key` is UNIQUE; a duplicate insert raises `IntegrityError` (verified).
- No refunds are seeded.

### From Step 2
- Pinned pydantic 2.14.4.
- Tools: `from app.tools import get_order_status, list_customer_orders, initiate_refund, get_refund_status`.
  Each opens its own short `SessionLocal()` session. All are wrapped by `@safe_tool` (`app/tools/_common.py`).
- Result shape: `{"ok": True, ...}` or `{"ok": False, "error": <code>, "message": <text>}`. Error codes:
  invalid_input, order_not_found, customer_not_found, order_not_delivered, refund_window_expired,
  amount_exceeds_refundable, idempotency_key_conflict, database_error. Step 6 can count `ok: False` as failures.
- Money is returned as strings ("2499.00"), dates as ISO strings, so results are JSON-safe for the LLM.
  Amount input accepts str/Decimal/JSON number; Pydantic turns float 100.1 into exactly Decimal('100.1').
- Inputs are normalised: order id is stripped and uppercased, email stripped and lowercased. Pydantic models use `extra="forbid"`.
- `initiate_refund` order of checks: idempotency key FIRST (a retry returns the same refund with `duplicate: True`;
  the same key with a different order or amount gives `idempotency_key_conflict`), then the order row is locked with
  `SELECT ... FOR UPDATE`, then status, the 30-day window, and the remaining amount. Pending and approved refunds count
  toward "already refunded"; rejected ones don't. `REFUND_WINDOW_DAYS` lives in `app/tools/refunds.py`.
- Step 5 must build the idempotency key deterministically (thread_id + order_id), and the key must be 8-128 chars.
- Tests: an autouse fixture in `tests/conftest.py` reseeds the DB before EVERY test (it wipes the dev DB). Finder
  fixtures pick orders by query with a 1-day margin from the 30-day boundary. The race test widens the race window
  with a monkeypatched sleep. Without that sleep it passed even with the lock removed (verified), so keep the sleep.
- `python -m scripts.demo_tools` reseeds the DB and prints one call of each tool.
