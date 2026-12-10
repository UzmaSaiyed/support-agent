# Progress

| Step | Status | Notes |
|---|---|---|
| 1. Setup + database | done (2026-12-11) | Postgres 16 + Redis 7 in Docker, 30 seeded orders, deterministic |
| 2. Tool functions | done (2026-12-11) | 4 tools in `app/tools/`, 31 tests incl. concurrency |
| 3. LLM + order agent | done (2026-12-11) | Gemini via `init_chat_model`, hand-written tool loop, fallback model |
| 4. Router + LangGraph + checkpointing | done (2026-12-11) | router → order/refund agents or handoff; Postgres checkpointer; crash test passes |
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

### From Step 3
- LLM provider: Google Gemini (`LLM_PROVIDER=google_genai`, key in `.env` as `GOOGLE_API_KEY`).
  Pinned langchain 1.5.3, langchain-core 1.9.3, langchain-google-genai 4.6.0. Installing these also pulled in
  langgraph 1.3.2 (not pinned yet; pin it in Step 4).
- Models (tested 2026-12-11): gemini-2.5-* return 404 "no longer available to new users", even though they appear
  in the model list. gemini-3.8-flash / 3.5-flash were often overloaded (503/504). Defaults:
  `LLM_MODEL=gemini-3.5-flash-lite`, `LLM_FALLBACK_MODEL=gemini-3.1-flash-lite`.
- Gemini 3.x ignores `temperature` and warns about it, so `LLM_TEMPERATURE` is optional (empty = not sent).
- `app/llm.py`: `get_chat_model(name)` (cached) and `get_model_with_tools(tools)`. Tools must be bound to EACH
  model before `.with_fallbacks()`, because a RunnableWithFallbacks has no `bind_tools`. If both models fail,
  LangChain re-raises the PRIMARY's error, which hides the fallback's error. Remember this when debugging.
- Gemini can return `AIMessage.content` as a list of blocks, so always read `msg.text` (a property in core 1.x),
  not `msg.content`.
- `app/agents/lc_tools.py`: the LLM-facing arg schemas use plain `str` fields. The real validation stays inside
  the Step 2 tools, so bad args give `ok: False` results, not exceptions. `initiate_refund` is NOT wrapped yet:
  Step 5 must inject the idempotency key in code, never let the LLM choose it.
- `app/agents/order_agent.py`: `run_order_agent(history, model=None, tools=..., on_tool_call=None)` returns only
  the NEW messages. The system prompt is added on each call, not stored in history. MAX_TOOL_ROUNDS=5, then a
  safe fallback reply. Unknown tool names and LangChain arg errors become error results. Step 4 can reuse
  SYSTEM_PROMPT and ORDER_AGENT_TOOLS when the loop moves into LangGraph.
- Tests: offline tests use `ScriptedModel` (GenericFakeChatModel + a no-op bind_tools) in
  `tests/test_order_agent.py`. Live tests are marked `@pytest.mark.llm` and skipped without `GOOGLE_API_KEY`
  (run `pytest -q -m "not llm"` to skip them). Each live test makes about 2 API calls.
- PowerShell gotcha: `python -c "..."` loses inner double quotes, so put multi-line checks in a .py file.

### From Step 4
- Pinned langgraph 1.3.2 and langgraph-checkpoint-postgres 3.3.0 (this brings in psycopg-pool 3.3.4).
- Graph (`app/graph/`): `state.py` (SupportState = MessagesState + intent, sentiment, customer_email,
  failed_attempts, needs_human), `router.py` (RouteDecision + ROUTER_PROMPT + `classify`), `nodes.py`,
  `builder.py` (`build_graph(checkpointer, router_llm=None, agent_model=None)` + `postgres_checkpointer()`).
  Diagram: `docs/graph.md`, regenerate with `python -m scripts.draw_graph`.
- Agent loop in the graph: `X_agent` → `tools_condition` → `X_tools` (ToolNode) → back to `X_agent`. ToolNode
  already turns unknown tools and missing args into error ToolMessages (not JSON), so `run_order_agent` from
  Step 3 is no longer used by the graph. It stays for learning, and its tests still pass.
- `agent_view()`: an agent sees earlier turns as text only, plus the full current turn. This avoids sending
  another agent's tool calls to a model that doesn't have those tools. MAX_TOOL_ROUNDS counts per customer
  message.
- The router sees a plain-text transcript of the last 6 Human/AI texts. It returns intent, sentiment and an
  optional email. The email is cleaned with `CustomerEmailInput` and only overwrites state when it is valid.
  The known email is added to the agent's system prompt.
- `get_structured_model(schema)` in `app/llm.py`: `with_structured_output` is applied to each model before the
  fallback. Gemini's default method is `json_schema`, and `str | None` fields work.
- The refund agent is read-only (`REFUND_AGENT_TOOLS` = get_order_status, get_refund_status) and is told not to
  claim a refund was created. Step 5 adds `initiate_refund` plus the approval gate.
- `handoff` is a placeholder: it sets `needs_human=True` and sends a fixed reply. Intent `other` (including "hi")
  also goes there for now, as PLAN says. Step 6 should probably give greetings and general questions a friendly
  answer instead. `failed_attempts` is defined but not updated yet (Step 6).
- Checkpointer: `PostgresSaver` needs a `postgresql://` URL. We convert from SQLAlchemy's `postgresql+psycopg://`.
  `setup()` runs on every open and is idempotent. Its tables (`checkpoints*`) are not touched by `seed_db`. In
  tests, clean up with `saver.delete_thread(thread_id)`. Step 8 (FastAPI) should use a connection pool instead
  of `from_conn_string`.
- The CLI streams with `stream_mode="updates"` to show router and tool steps, and sends only the new
  HumanMessage (the checkpointer plus the add_messages reducer do the rest). Demo threads `crash-test-1` and
  `crash-test-other` stay in the DB.
- Tests: `tests/fakes.py` (ScriptedModel records its inputs, BrokenModel, `fake_router`), `tests/test_graph.py`
  (offline, including the Postgres restart test), `tests/test_router.py` (13 live tests, about 13 Gemini calls).
  The full suite makes about 17 LLM calls and takes about 90s; `pytest -q -m "not llm"` takes about 18s.
