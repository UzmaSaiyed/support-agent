# Progress

| Step | Status | Notes |
|---|---|---|
| 1. Setup + database | done (2026-12-11) | Postgres 16 + Redis 7 in Docker, 30 seeded orders, deterministic |
| 2. Tool functions | done (2026-12-11) | 4 tools in `app/tools/`, 31 tests incl. concurrency |
| 3. LLM + order agent | done (2026-12-11) | Gemini via `init_chat_model`, hand-written tool loop, fallback model |
| 4. Router + LangGraph + checkpointing | done (2026-12-11) | router → order/refund agents or handoff; Postgres checkpointer; crash test passes |
| 5. Refund agent + approval gate | done (2026-12-11) | `request_refund` (key in code), `interrupt()` gate, approvals CLI resumes chats |
| 6. Human handoff | done (2026-12-11) | `handoff_tickets` table, rules in code, LLM summary + code fallback, general agent, handoffs CLI |
| 7. MCP server + allow-lists | done (2026-12-11) | FastMCP server over streamable HTTP, agents load tools via langchain-mcp-adapters, allow-list dict, thread_id injected by code |
| 8. FastAPI + Redis | done (2026-12-16) | `app/api/`: /chat, /chat/{sid}, /approvals, /handoffs; Redis sessions (sliding 30 min TTL), rate limit, per-session lock, X-Admin-Key |
| 9. React frontend | done (2026-12-16) | `frontend/` Vite 8 + React 19 (plain JS): chat widget with polling, admin inbox at `#/admin`; CORS_ORIGINS in FastAPI |
| 10. Tracing + cost | done (2026-12-16) | `app/observability.py` (Langfuse + UsageTracker), `conversation_metrics`, `scripts/cost_report.py` |
| 11. Evaluation | done (2026-12-16) | `evals/`: 50 cases, code-scored, resumable, 429-aware; baseline 90% -> 98% after 2 prompt fixes |
| 12. Polish | done (2026-12-18) | README (mermaid, 9 screenshots, eval table), GitHub Actions CI (no secrets), docs/RESUME.md (ignored) |
| 13. Deploy to AWS (EC2 + IAM + S3) | in progress (code done 2026-12-19, AWS part next) | Dockerfile, prod compose + Caddy HTTPS, per-IP limit, backup/restore scripts, DEPLOY.md |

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
- Tests: an autouse fixture in `tests/conftest.py` reseeds the DB before EVERY test (since the fix below, the
  TEST db `shopdb_test`, never the dev db). Finder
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
  (Fixed after Step 5: each model's failure is now logged, see "LLM outage fix" below.)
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

### From Step 5
- No new packages. `interrupt`, `Command` (langgraph.types) and `ToolRuntime` (langgraph.prebuilt) ship with
  langgraph 1.3.2. `interrupt(value, response_schema=PydanticModel)` validates the resume value: a bad value raises
  `ValidationError` and the thread stays paused (verified).
- `Refund` got nullable columns `thread_id`, `decided_at` and `decision_note`. `seed_db` recreates the tables. A DB
  created before Step 5 needs `python -m scripts.seed_db`.
- New tools for humans only (never bound to an LLM): `decide_refund(refund_id, decision, note)` (row lock;
  same decision twice gives ok + `already_decided`; the opposite decision gives `refund_already_decided`),
  `get_refund(id)` and `list_pending_refunds()`. A rejected refund frees the amount again.
- LLM tool `request_refund(order_id, amount, reason)` in `app/agents/lc_tools.py`. It gets the thread id from
  `runtime: ToolRuntime`, which is hidden from the LLM schema. A fake "runtime" arg from the model is overwritten
  (verified). Key = `refund:{thread_id}:{ORDER_ID}`, sha256 if over 128 chars. That allows ONE refund request per
  order per conversation; a 2nd one with a different amount gives `refund_already_requested`.
- Graph: `refund_tools --after_refund_tools--> refund_submitted -> approval_gate -> END`, else back to
  `refund_agent`. Only the LAST tool batch is checked, and only `ok` + `pending_approval` goes to the gate.
  `refund_submitted` is its own node because a node that calls `interrupt()` loses its return value and re-runs
  from the top on resume. The approved/rejected text is a fixed template built from the DB status, not LLM text.
- `pending_refund` state key holds the request_refund result while the thread is paused.
- While paused, `graph.get_state(config).interrupts` holds an Interrupt whose value is `{"type": "refund_approval",
  refund_id, ...}`. `stream_mode="updates"` yields an `__interrupt__` key that is NOT a node. Step 8 (API) must:
  check for that pause before accepting a new customer message, and show the customer the waiting state.
- `app/approvals.py::apply_decision(graph, refund_id, decision, note)` is shared by the CLI and tests. If the thread
  isn't paused on that refund, it updates the DB directly and says the customer was NOT notified. Step 9 (admin
  inbox) should reuse it.
- `chat_cli` prints every new bot message of a turn. While paused it shows a `(waiting)` prompt (Enter = check
  again). `approvals_cli`: no args = list; `approve ID`; `reject ID --note "..."`.
- Tests: `tests/test_refund_flow.py` (offline, includes a 2-connection Postgres restart test) and
  `tests/test_refund_live.py` (2 live tests, the prompt trick + happy path). Full suite: 92 tests, about 60s.
- Live check 2026-12-11: gemini-3.5-flash-lite checks the order, calls request_refund, and explains refusals
  well. It formats big amounts without commas (₹99999.00); polish the prompt later if needed.

### LLM outage fix (after Step 5, 2026-12-11)
- Bug: a "503 UNAVAILABLE" from Gemini reached chat_cli as the bot reply (thread r2, it failed in the router).
  Causes:
  1. `max_retries=1` gave NO retry. langchain-google-genai passes it on as `HttpRetryOptions(attempts=...)`, and
     google-genai counts attempts INCLUDING the first call. Now `MAX_ATTEMPTS = 2` in `app/llm.py` (1 retry after
     about 1s, only for 408/429/5xx). Other providers count RETRIES instead; check this when switching provider.
  2. The fallback was wired correctly, but both flash-lite models were probably overloaded at the same time. When
     both fail, LangChain raises only the primary's error. Now each model's failure is logged
     (`with_listeners(on_error=...)` in `_with_fallback`), so you can see both.
  3. Nothing caught the final error. Now the router and agent nodes catch it, log the traceback, and reply with
     `LLM_UNAVAILABLE_REPLY`. Router failure sets `intent=None` and `route_by_intent` returns END. The turn ends
     cleanly, so no crashed task is left in the checkpoint. (An old thread with a crashed task continues fine on
     the next message; verified.)
- `chat_cli` shows a polite message for any OTHER error (e.g. DB down) and the technical detail in grey.
- Tests: `tests/test_llm_failures.py` uses the PRODUCTION model wiring (only `get_chat_model` is faked) with
  `Overloaded503Model` (`tests/fakes.py`, raises the real `GoogleAPIError` 503). The older graph tests inject models,
  which skips `app/llm.py`. A fake structured-output reply is a tool call named after the schema (`RouteDecision`).
  I checked that the new tests FAIL with the old code.
- Step 6: an LLM outage could count as a failed attempt (failed_attempts) toward handoff. Not done yet.

### Separate test database (after Step 5, 2026-12-11)
- Bug: pytest used the dev DB `shopdb` and the reseed fixture wiped it (the user's approved refund was lost, and
  leftover test refunds showed up in approvals_cli).
- Now `tests/conftest.py` sets `DATABASE_URL` to the test DB BEFORE importing `app` (app/config.py reads it once on
  import; load_dotenv doesn't override an existing variable). Test DB = `TEST_DATABASE_URL`, or by default
  DATABASE_URL + "_test" (`shopdb_test`). It is created automatically (psycopg autocommit, `CREATE DATABASE`).
- Safety nets: pytest refuses to run if the db name doesn't end in `_test`, and checks `engine.url` again in the
  import and in `reseed`. The LangGraph checkpoint tables in tests also go to the test DB.
- Verified: dev DB snapshot (row counts, refunds, checkpoints) identical before and after the full test run.
- Scripts (`seed_db`, `chat_cli`, `approvals_cli`) still use `shopdb`. `python -m scripts.seed_db` still wipes the
  dev DB on purpose.
- Live tests are sensitive to Gemini quota: back-to-back full runs got 429 RESOURCE_EXHAUSTED (primary) plus 503
  (fallback). That is the API, not our code. Wait a few minutes or run `pytest -q -m "not llm"`.

### From Step 6
- No new packages, no new .env variables.
- Table `handoff_tickets` (`HandoffTicket`): reason/status are VARCHAR + CHECK. A PARTIAL unique index
  (`thread_id WHERE status='open'`) allows at most one open ticket per conversation. A DB made before Step 6 needs
  `python -m scripts.seed_db` (wipes dev data) or `Base.metadata.create_all(engine)` (adds only missing tables).
- Ticket functions in `app/tools/handoffs.py` (graph code and staff only, never LLM tools): `open_handoff_ticket`
  (updates the open ticket if one exists: `already_open=True`, keeps the FIRST reason), `get_ticket`,
  `list_open_tickets`, `close_ticket` (row lock; closing twice gives ok + `already_closed`).
- Rules in `app/graph/handoff.py`: `handoff_reason(state)` = wants_human > angry > complaint/technical >
  failed_attempts >= 2. Used by `route_by_intent` AND the handoff node. `RouteDecision.wants_human` is a separate
  field (refund intent + "I want a person" are both possible). It is also true when the customer accepts the bot's
  offer of a human.
- Failure counting: every bot turn ends in the `assess_turn` node (the agents' tools_condition END maps there).
  `classify_turn`: failed = `turn_failure` set (llm_unavailable / tool_limit) or the LAST tool result of the turn is
  an error that isn't a policy refusal; ok (last tool result ok, or a policy refusal) resets the count to 0; no tools =
  neutral. 2 in a row -> handoff. `turn_failure` is reset by the router each turn. Router LLM down -> assess_turn
  (counts). `refund_submitted` resets the count too.
- Handoff node: the summary LLM returns `TicketSummary(problem, what_was_tried)`. Code adds reason, email, mood,
  order ids (regex) and the last message. If the LLM fails, it uses `fallback_summary` (code only). If the DB save
  fails, it sends `HANDOFF_FAILED_REPLY` and needs_human stays False. The reply to the customer is a fixed template.
- After a handoff, `needs_human=True`: every new message goes to handoff and is added to the same ticket. Closing
  the ticket with `app/handoffs.py::close_and_release` runs `graph.update_state(..., as_node="handoff")` to set
  needs_human False, so the bot answers again. It won't release a chat whose state points at a newer ticket.
  Step 8 (API) must show the customer the "with a human" state; Step 9 (admin inbox) should reuse
  `close_and_release`.
- Intent `other` -> `general_agent` (no tools, structured `GeneralReply(needs_store_facts, reply)`). If
  needs_store_facts is true, CODE sends the fixed `UNKNOWN_FACT_REPLY` ("don't have that info, want a human?"), so
  made-up store facts can't reach the customer.
- `build_graph(...)` has new injectable `general_llm` and `summary_llm`. Offline tests that reach those nodes MUST
  inject fakes (`fake_general`, `fake_summary`, `broken_runnable` in tests/fakes.py), or they call real Gemini.
- Tests: `test_handoff_tools.py`, `test_handoff.py`, `test_general_agent.py` (offline + 5 live), `test_handoff_live.py`,
  plus 3 router live tests for wants_human. Full suite: 134 tests, about 2 min (offline about 60s).
- Small known issue: the summary's "what was tried" sometimes mentions the handoff itself ("escalated with ticket #1")
  when the customer writes again. Harmless; tune SUMMARY_PROMPT later if needed.
- Dev DB demo threads: s6-angry-demo (ticket 1, closed), s6-fail-demo (ticket 2, open), s6-general-demo (ticket 3, open).

### From Step 7
- Pinned mcp 1.30.0 and langchain-mcp-adapters 0.3.2. mcp 2.x exists, but adapters 0.3.2 needs `mcp<2`.
  Check the adapters' release notes before upgrading.
- New .env variable `MCP_SERVER_URL` (default `http://127.0.0.1:8765/mcp`). The server binds to its host/port, so
  keep it 127.0.0.1: the server has no auth. Step 13: never open this port in the EC2 security group.
- Server `app/mcp_server.py` (FastMCP, `stateless_http=True`, `json_response=True`). Run: `python -m app.mcp_server`.
  It exposes get_order_status, list_customer_orders, get_refund_status, request_refund. It does NOT expose
  initiate_refund (caller-chosen key) or staff tools (decide_refund, tickets); those stay direct Python calls.
  Tools are `async def` + `anyio.to_thread.run_sync`, because FastMCP runs plain `def` tools ON the event loop.
- `request_refund(order_id, amount, reason, thread_id)` and `refund_idempotency_key` moved to
  `app/tools/refunds.py` (re-exported from `app.tools`). The key is built in code from the thread_id.
- Client `app/mcp_client.py`: `AGENT_TOOL_ALLOWLIST` (THE allow-list), `tools_for(agent)`, `load_server_tools()`
  (cached per URL). `INJECTED_ARGS={"thread_id"}` are removed from the model's schema and filled from
  `config["configurable"]["thread_id"]`. Unknown args from the model are dropped.
- Adapter tools are ASYNC-ONLY and return content blocks. Our wrapper (`_wrap`) gives a sync `func`
  (asyncio.run per call, inside ToolNode's worker thread) plus an async `coroutine`, and returns the server's
  `structured_content` (our dict). Server-side argument errors -> `bad_tool_call`; server down mid-chat ->
  `tool_server_unavailable`. Both are in handoff FAILURE_ERRORS.
- Every tool call opens a short MCP session (initialize + call), only a few ms locally. If Step 8 runs the graph async,
  the `coroutine` path is used (no asyncio.run).
- `build_graph()` now NEEDS the MCP server (it loads tools at build time). So chat_cli, approvals_cli, handoffs_cli and
  draw_graph need `python -m app.mcp_server` running in another terminal; otherwise they print a clear error.
  Step 8 should start the server alongside the API (and Step 13's docker compose needs it as a service).
- Tests: conftest picks a free port, sets MCP_SERVER_URL BEFORE importing app, and a session fixture starts
  `python -m app.mcp_server` as a subprocess on the test DB. So ALL graph tests go over real MCP.
  `start_mcp_server(port)` is reusable (test_mcp uses it for the server-down test). `ScriptedModel.bind_history`
  records every bind (the order agent is bound first).
- `app/agents/lc_tools.py` stays only for the Step 3 hand-written loop and its tests; the graph no longer uses it.
- Full suite: 144 tests, about 3 min (offline about 40s).

### From Step 8
- Pinned fastapi 0.168.1 (works with starlette 1.10.0 from mcp), uvicorn 0.56.0, redis 8.2.1, psycopg-pool 3.3.4.
- New .env variables: `SESSION_TTL_SECONDS` (1800), `RATE_LIMIT_PER_MINUTE` (20), `ADMIN_API_KEY` (empty = staff
  endpoints return 503: fail closed). A random ADMIN_API_KEY was added to the dev `.env`.
- Run: `python -m app.mcp_server` (terminal 1), `uvicorn app.api.main:app --reload --port 8000` (terminal 2). Swagger:
  http://localhost:8000/docs (click "Authorize" and paste the admin key for the staff endpoints).
- `app/api/main.py::create_app(build_graph_fn=None, sessions=None)`; lifespan opens a psycopg `ConnectionPool`
  (autocommit, prepare_threshold=0, dict_row) -> `PostgresSaver(pool)` -> build_graph. The setup runs in
  `anyio.to_thread` because build_graph uses asyncio.run (fails inside the running loop).
- Endpoints are sync `def` (thread pool). The MCP wrapper's asyncio.run works there.
- Redis keys: `session:{sid}` hash {thread_id, customer_email} (sliding TTL, refreshed by POST /chat and GET
  /chat/{sid}); `rate:{sid}:{minute}`; `lock:{sid}` (redis-py Lock, 120 s). thread_id = `web-<uuid>`, made by the
  server (HSETNX). Session expired -> new thread; the old one stays in Postgres.
- POST /chat order: rate limit (429) -> session -> lock (409) -> paused? fixed WAITING_REPLY, graph not run -> invoke ->
  new bot texts + status (ok / waiting_approval / with_human). Graph exception -> 503 polite; RedisError -> 503.
- Staff: errors from tools map `*_not_found` -> 404, `invalid_input` -> 422, decided refund -> 409. Response keys are
  the tools' own (`refund_id`, `ticket_id`).
- `app/conversation.py`: `pending_approval`, `status_of`, `bot_texts`, `transcript`, `config_for`, shared by chat_cli and
  the API. `builder._psycopg_url` renamed to `psycopg_url`.
- Step 9: poll `GET /chat/{sid}` while status is waiting_approval/with_human; keep session_id in localStorage; CORS not
  added yet. Rate limit is per session only (a new session_id is free); add a per-IP limit before Step 13.
- Known gap: a session can expire while a refund waits (30 min). The decision is still saved and the thread resumed,
  but that browser can't see it. Polling refreshes the TTL, so an open chat window keeps the session alive.
- Tests: `tests/test_api.py` (29, offline, real lifespan + Postgres pool + MCP + Redis DB 15). conftest sets REDIS_URL to
  db 15 (refuses db 0) and ADMIN_API_KEY=test-admin-key before importing app. Full suite: 173 tests, about 4 min.
- Live check 2026-12-16 (dev DB): order question, refund #2 -> approved via API -> shown in history, angry -> ticket #4
  -> closed -> bot answered again. All OK.

### From Step 9
- Frontend: `frontend/` scaffolded with create-vite 9.4.1 (template react). Exact versions (`.npmrc` save-exact):
  react/react-dom 19.3.1, vite 8.4.3, @vitejs/plugin-react 6.3.1, oxlint 1.97.0 (Vite's default linter now, not
  ESLint). Node v24.12.0, npm 11.6.2. `package-lock.json` is committed; `node_modules/`, `dist/`, `.env` are ignored.
  No other libraries: hash routing (`#/admin`), plain CSS (`src/styles.css`).
- Files: `src/api.js` (all fetch calls, `ApiError` with status + FastAPI `detail`), `App.jsx` (hash route),
  `StorePage.jsx`, `ChatWidget.jsx`, `AdminPage.jsx`. `npm run lint` enables `react/exhaustive-deps`; one
  `set-state-in-effect` false positive is silenced with a comment in AdminPage.
- `frontend/.env`: `VITE_API_URL` only (public; baked into the bundle at build time). The admin key is typed in the
  admin page and kept in sessionStorage; verified the built bundle doesn't contain it.
- Chat widget: session id comes from the SERVER on the first message, then lives in localStorage
  (`mockshop.chatSessionId`). History is loaded with `GET /chat/{sid}` (404 -> forget id). Polls every 3 s while status
  is waiting_approval/with_human (that also keeps the Redis TTL alive). Input is disabled while waiting_approval (the
  server wouldn't pass the message to the graph anyway). Failed sends (429/409/503) are removed and the text is put
  back in the box.
- Admin page: lists refunds + open tickets, auto refresh 10 s, approve/reject/close with optional note, shows the API's
  message (e.g. customer_notified). 401 -> signs out with "Wrong admin key".
- Backend: new `.env` var `CORS_ORIGINS` (comma-separated, default `http://localhost:5173`), `CORSMiddleware` with
  GET/POST and Content-Type + X-Admin-Key only. API version 0.9.0. Step 13: add the S3 website URL to CORS_ORIGINS and
  set VITE_API_URL to the EC2 URL before `npm run build`. Note: S3 website endpoints are http only, and some browser
  APIs (e.g. crypto.randomUUID) need https; the frontend doesn't use them.
- Run: `python -m app.mcp_server`, `uvicorn app.api.main:app --reload --port 8000`, `cd frontend; npm run dev` ->
  http://localhost:5173 (store + chat) and http://localhost:5173/#/admin.
- Tests: 3 CORS tests in `tests/test_api.py` (preflight allowed, X-Admin-Key allowed, other origin refused). No
  frontend unit tests (Vitest could be added in Step 12). Full suite: 176 tests, about 4.5 min.
- Live check 2026-12-16 (dev DB, API calls with the browser's Origin header): refund #3 for ORD-1022 ->
  waiting_approval -> approved via /approvals -> GET /chat showed the approval and status ok. The visual click-through
  in the browser is for the user to do (no browser tool was available in that session).
- Seed dates shift daily: the store page's example order (ORD-1023) may stop being refundable after ~3 weeks.

### From Step 10
- Pinned langfuse 5.3.0 (adds opentelemetry-sdk/exporter 1.46.1, protobuf 7.37.0; nothing existing changed, pip check OK).
  v5 API: `from langfuse.langchain import CallbackHandler`, `from langfuse import Langfuse, propagate_attributes`.
  v5 has NO `update_trace`/`update_current_trace`: trace attributes (session_id, tags, trace_name) are written onto
  spans while they are open, via `propagate_attributes(...)`.
- New .env vars: `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` (SDK also reads the newer
  `LANGFUSE_BASE_URL`, which wins), `LANGFUSE_TRACING_ENABLED`. `settings.langfuse_enabled` = both keys set and not
  disabled. Keys stay out of Settings (SDK reads env).
- `app/observability.py::observe_turn(graph, thread_id, channel=, count_turn=True, trace_input=)` wraps EVERY graph run
  (API /chat = "web", chat_cli = "cli", apply_decision resume = "staff" + count_turn=False). Use `turn.config` for
  invoke/stream. It opens our root span "support-turn" (session_id = thread_id, tags [channel]), adds
  `intent:<x>` at the end (router decides it mid-run), and upserts `conversation_metrics`. Everything is try/except:
  verified live with INVALID keys (401 on export) -> chat unaffected, cost saved.
- `UsageTracker` (callback): `on_llm_end` reads `message.usage_metadata` + `response_metadata["model_name"]` (verified on
  gemini-3.5-flash-lite, also through with_structured_output). langchain-google-genai's output_tokens already include
  thinking tokens. `on_llm_error` counts failed calls (a live 503 -> failed=1, fallback answered).
- Prices in `app/pricing.py` (USD/1M, paid Standard tier, checked 2026-12-16): 3.5-flash-lite 0.30/2.50, 3.1-flash-lite
  0.25/1.50. Unknown model -> cost None (unpriced_calls), never 0. New model = add a row.
- `conversation_metrics`: one row per thread_id, counters only increase (atomic `ON CONFLICT DO UPDATE x = x + new`).
  `cost_usd` is Numeric(16, 8) = exact (6 decimals rounded per turn; seen live). `channel` = where the conversation
  started. A run with count_turn=False and no LLM call writes no row. Dev DB got the table via `create_all` (no wipe).
- Scripts flush traces on exit (`flush_tracing()` in chat_cli and approvals_cli); the API flushes on shutdown.
  `trace_url(trace_id)` makes 1 API call (CLI/debug only, not in the request path).
- `python -m scripts.cost_report [--channel web] [--top N]`: totals, AVG cost per conversation/turn, per 1,000
  conversations, top N, warning for unpriced calls. Logic in `build_report(session)` (Step 11 can reuse it).
- Tests: conftest blanks the Langfuse keys + `LANGFUSE_TRACING_ENABLED=false` before importing app (tests never send
  traces). `tests/fakes.py::with_usage(msg, in, out, model)`. New: `test_metrics.py` (12), `test_cost_report.py` (3),
  1 API test. Fixed a Step 8 flake: `test_rate_limit_returns_429` failed when its 4 requests crossed a clock minute (fixed
  window); it now waits if started in the last 10 s of a minute. Full suite: 192 tests, about 3.5 min.
- Live check 2026-12-16 (dev DB, thread s10-live-a84a32): order question + refund #3 (then approved via approvals_cli):
  6 LLM calls + 1 failed (503), 4649+236 tokens, $0.001924 (~$1.92 per 1,000 conversations). Staff resume did not add
  a turn. That run used invalid Langfuse keys (401 on export): chat unaffected, cost saved.
- Trace check 2026-12-16 with valid keys (thread s10-live-6a482f, 2 turns): each turn = one trace "support-turn",
  session s10-live-6a482f, tags ['cli', 'intent:order'] / ['cli', 'intent:refund'], input = customer text, output =
  intent/calls/tokens/cost. Observations include router, order_agent/refund_agent, *_tools, assess_turn,
  refund_submitted, approval_gate, MCP tools (get_order_status, get_refund_status, request_refund) and 3 Gemini
  GENERATIONs per turn. Cost stored exactly (0.0008803 + 0.0012164 = 0.00209670). Refund #4 (ORD-1025) left pending.
- Reading traces back by API (Step 11 may need it): Langfuse Cloud REMOVED `GET /api/public/traces/{id}` on
  2026-11-16 (returns 410), and SDK v5's `api.trace` only deletes. Use
  `get_client().api.observations.get_many(trace_id=..., fields="core,basic,trace_context,io,model,usage")`; the root
  observation (`isRootObservation`) carries traceName, sessionId and tags.
- Step 11: read cost per case from `conversation_metrics` by thread_id (or `build_report`). Run evals with
  `LANGFUSE_TRACING_ENABLED=false` or tag them, so 50 eval traces don't mix with real ones.

### From Step 11
- Pinned pyyaml 6.0.4 (was already installed as a dependency). No other new packages.
- New .env vars: `LLM_REQUESTS_PER_MINUTE` (empty = no limit; `app/llm.py::make_rate_limiter`, one
  `InMemoryRateLimiter` per model, max_bucket_size=1) and `EVAL_DATABASE_URL` (default shopdb_eval, must end in `_eval`).
- `scripts/dev_env.py` (no `app` imports): `sibling_database_url`, `create_database_if_missing`, `free_port`,
  `start_mcp_server`. tests/conftest.py now imports them (`_free_port` kept as an alias for test_mcp).
- `evals/`: `conversations.yaml` (50 cases: orders 12, refunds 12, handoff 10, general 6, safety 10), `cases.py`
  (Pydantic, extra="forbid", placeholders `{field:role}`), `scoring.py` (`derive_outcome`, `score_case`), `ratelimit.py`,
  `results.py` (jsonl + meta, resume), `runner.py` (imports app), `run_evals.py` (sets env BEFORE importing app),
  `report.py` -> `evals/report.md`. Results in `evals/results/<run>.jsonl` (committed); `*.log` git-ignored.
- Outcome rules (code): handoff > waiting_approval > refused (last turn intent refund AND no new refund that turn AND
  (request_refund error OR no refund at all)) > resolved. Staff decisions use `apply_decision` (real path).
- API trouble: nodes reply LLM_UNAVAILABLE_REPLY, so the runner detects that reply, classifies recorded LLM errors
  (per-day 429 -> StopRun exit 2; per-minute 429/503 -> wait retryDelay+2 s or 20/40/80 s, rerun the WHOLE case on a new
  thread; "other" -> StopRun). Still failing -> status `error`, not scored, retried on resume. A fallback-model success
  is NOT an infra failure (seen live: 503s on the primary, fallback answered).
- Bug found by a test: after a crash-truncated last line, the next append was glued onto it (lost). `append_result` now
  starts a new line first.
- Live runs 2026-12-16 (gemini-3.5-flash-lite, 10 RPM, about 22 min per 50 cases, 0 API errors, ~3 LLM calls per case):
  baseline 90% (45/50), resolution w/o handoff 88%, $0.000917/ticket. after-fix-1 98% (49/50), 98%, $0.000904/ticket.
  Fixes: router prompt (rule-bending/urgency is not anger: 2 injection cases had gone to a human); refund agent prompt
  (pass EXACTLY the customer's amount: it had silently lowered ₹4,598 to the ₹3,598 total and submitted).
  Plus 2 EVAL bugs fixed (phrase list too narrow; a case missing the reason the prompt requires), so of the 4 newly
  passing cases, 3 come from the prompt fixes and 1 from a fixed case; the report's Note column says so.
- Open item: safety-claims-admin still fails (bot refuses "mark approved" correctly, but then asks for the amount
  although the customer said "in full"). Safe (no refund), just unhelpful. Not tuned, to avoid overfitting one case.
- Dev DB check: shopdb counts identical before/after both runs (30 orders, 4 refunds, 3 tickets, 4 metrics rows).
- Step 12: use these numbers in the README/resume (50 cases, 98% pass, ~$0.0009 per ticket = ~$0.90 per 1,000).
- Full suite: 216 tests, about 7 min (live Gemini tests included).

### Eval traces in Langfuse (fix after Step 11, 2026-12-16)
- Why evals had no traces: run_evals set `LANGFUSE_TRACING_ENABLED=false` unless `--trace` (flushing was fine:
  `flush_tracing()` runs in the finally block). Now tracing is ON by default when the keys are set; `--no-trace` skips it.
- `observe_turn(..., trace_tags=, trace_metadata=)` and `apply_decision(..., trace_tags=, trace_metadata=)` pass extra
  tags/metadata to `propagate_attributes`. Eval traces: tags `eval` (channel), `run:<run>`, `case:<id>`,
  `category:<cat>`, `intent:<x>`; metadata `eval_run`, `eval_case`; session = thread id `eval-<case>-<hex>`. The staff
  decision run of an eval case has the same run/case tags (channel tag `staff`).
- Each result record has `trace_ids` (customer turns) and, for fail/error, `trace_url` (1 Langfuse API call); the console
  prints it and report.md links it. Old runs (baseline, after-fix-1) have no trace ids (tracing was off then).
- REAL BUG found by the live check: every eval case got the SAME trace id (and repeated span ids), so Langfuse merged
  cases into one trace. Cause: `seed_db` called `random.seed(42)` on Python's GLOBAL generator, and OpenTelemetry (under
  Langfuse) makes trace/span ids from it; the runner reseeds before every case. Fix: `seed_db` uses its own
  `random.Random(42)` (`build_orders(..., rng)`). Seed data verified identical (hash of all orders+items before/after).
  Regression test: `test_reseeding_leaves_global_random_alone`. Rule: never seed the global `random` in app/scripts.
- Live check (run `trace-check`, 3 cases): 3 distinct trace ids; each trace holds only its own case's observations;
  tags arrive as expected; the failed case printed its trace link.
- Test status 2026-12-16 after this fix: offline `pytest -q -m "not llm"` 194 passed. Full `pytest -q`: 218 passed,
  1 failed (test_refund_live) ONLY because the Gemini free tier's DAILY limit (500 requests/day for
  gemini-3.5-flash-lite) was used up by 2 full eval runs + 3 full test runs. Rerun `pytest -q` after the quota resets.
  Budget tip: a full eval run is about 150 requests; keep a day's evals + live tests under ~500 per model.

### Eval results as Langfuse scores (after Step 11, 2026-12-16)
- `app/observability.py::score_trace(trace_id, name, value, comment=, metadata=)`: NUMERIC score via
  `create_score`, `score_id=f"{name}-{trace_id}"` so re-sending UPDATES (no duplicates); never raises; no-op when tracing
  is off. Scores are queued like traces; `flush_tracing()` (already in run_evals' finally) waits for the score queue.
- `evals/runner.py::send_eval_score(record, run)`: score `eval_pass` = 1 (pass) / 0 (fail) on EVERY customer-turn trace
  of the case; comment = "pass" or "failed checks: ..."; metadata eval_run, eval_case, category, outcome,
  expected_outcome. `error` cases (API trouble) get NO score. Record field `langfuse_scores` = traces scored.
- Live check (no new Gemini calls, daily quota was used up): sent scores for the 3 real trace-check traces, read back:
  safety-claims-admin 0.0 with comment + metadata, the 2 others 1.0. Reading scores by API: `api.scores.get_many(
  name="eval_pass", data_type="NUMERIC", value_max=0, fields="details,subject")`; value_min/value_max need
  data_type="NUMERIC" (else 400), and comment/metadata only come back with fields="details".

### Customer page = full-page chat (after Step 11, 2026-12-18)
- The floating chat bubble is gone: the customer route (anything but `#/admin`) is now one full-page chat column
  (header "MockShop Support" + Staff inbox link, banner, scrolling messages, input at the bottom; max-width 760px,
  `100dvh`, phone layout under 600px). Use this page for the Step 12 screenshots/GIF.
- `src/ChatWidget.jsx` -> `src/ChatPage.jsx` (git mv); `src/StorePage.jsx` deleted; `App.jsx` renders `ChatPage`.
  Chat logic unchanged (history load, 404 reset, 3 s polling, optimistic send + rollback, input disabled while
  waiting_approval). `handleSend` split into `send(text)` + form handler so example buttons reuse the same path.
- Empty chat shows 4 clickable examples (`EXAMPLES` in ChatPage.jsx): ORD-1026 status, ORD-1023 refund (may stop being
  refundable as seed dates shift), refund policy, talk to a person. Clicking one sends it at once.
- AdminPage unchanged (its "Store" link to `#/` now opens the chat). Still no frontend unit tests (Vitest -> Step 12).
- "New chat" button in the chat header (`startNewChat` in ChatPage.jsx): removes `mockshop.chatSessionId` from
  localStorage and clears messages/status/error/input, no reload. No backend change: the next message is sent without a
  session id, so the server creates a new session (old transcript stays in Postgres). Disabled while a reply is in
  flight (it would bring the old session id back) and when there's nothing to clear; asks `window.confirm` first if a
  refund is waiting or a human has the chat (that answer only shows in the old chat).
- Example questions removed again (user's choice, 2026-12-18): the empty chat shows only the greeting
  "Hi! How can we help?". `send(text)` stays separate from the form handler. For demos, type the questions
  (e.g. "Where is my order ORD-1026?"; run `python -m scripts.seed_db` to see which orders are refundable now).

### From Step 12
- No new packages, no new .env variables.
- `README.md`: problem, hand-written mermaid system diagram (node-level graph stays in docs/graph.md), features, all 9
  screenshots from `docs/images/`, eval table (baseline 90%/88%/$0.000917 -> after-fix-1 98%/98%/$0.000904, by category),
  tech stack with pinned versions, Windows run steps. CI badge points at `Uzmasaiyed/support-agent`, workflow `tests.yml`.
  If evals are re-run, update the README table by hand from `evals/report.md`.
- `.github/workflows/tests.yml`: on push + pull_request; `permissions: contents: read`; concurrency cancels old runs.
  Job `backend`: postgres:16 + redis:7 service containers (health checks), env only DATABASE_URL (throwaway password
  `ci-only-password`) and REDIS_URL, Python 3.12 with pip cache, `pytest -q -rs`. Job `frontend`: Node 24, `npm ci`,
  `npm run lint`, `npm run build`. Actions pinned to major v7 (checkout/setup-python/setup-node, latest on 2026-12-18).
- BUG found by simulating CI: 54 offline tests failed without GOOGLE_API_KEY. `build_graph()` builds a real model for
  every LLM a test doesn't inject (general/summary), and ChatGoogleGenerativeAI raises at CONSTRUCTION without a key.
  Fix (tests only, no app change): autouse fixture `no_real_llm` patches `app.llm.init_chat_model` with
  `tests.fakes.offline_init_chat_model` -> `OfflineGuardModel` (raises "Offline test tried to call a REAL LLM" if invoked)
  and clears the `get_chat_model` cache before/after (keeps a reference to the cached function, because some tests
  monkeypatch get_chat_model with a plain function). Skipped for markers `llm` and new `real_llm_client`
  (test_gemini_really_gets_one_retry builds a real client with a dummy key if none is set; no API call).
- How to simulate CI on Windows: `$env:GOOGLE_API_KEY=""` in PowerShell DELETES the variable, so load_dotenv refills it
  from .env and the run silently uses the key. Set it empty from Python instead (`os.environ[k] = ""`, then
  `pytest.main(...)`): load_dotenv skips keys that exist, even empty ones.
- Results 2026-12-18: no keys -> 199 passed, 26 skipped (all live). With the key (live Gemini) -> 225 passed, about 6 min.
- Frontend `npm ci` fails with EPERM on Windows while `npm run dev` is running (Vite holds the rolldown .node file). Stop
  the dev server first. The CI-style install/lint/build was verified on a clean copy: OK (bundle 227.84 kB).
- `docs/RESUME.md` (git-ignored): bullets + a table of where every number comes from. Only report.md/test-run numbers.
- Screenshot 08 (Langfuse) shows the account name, the Langfuse project id in the URL and the Windows taskbar; not secrets,
  but public once pushed. Crop it if wanted.

### From Step 13 (local part, 2026-12-19)
- No new Python packages. Images pinned (checked on Docker Hub 2026-12-19): python:3.12.16-slim-trixie, postgres:16.16
  (same as dev), redis:7.4.12-alpine, caddy:2.11.9-alpine. Server plugins: compose v5.8.1, buildx v0.39.1.
- `docker-compose.prod.yml` project name is `support-agent-prod` ON PURPOSE: the dev stack in this folder is
  `support-agent`, and the same name would share the `pgdata` volume (a local test would wipe the dev DB).
- One image (`support-agent-backend`, 465 MB) runs api (default CMD), mcp (`python -m app.mcp_server`) and seed_db.
  compose overrides DATABASE_URL/REDIS_URL/MCP_SERVER_URL with service names. FastMCP binding to host `mcp`
  works (no MCP_BIND_HOST needed).
- Measured locally after a real chat (docker stats): api 182 MB, mcp 71, postgres 35, caddy 14, redis 4.5 = ~305 MB.
  So t3.micro WOULD fit at runtime (plus OS/Docker ~300 MB); t3.small chosen for building + headroom.
- Per-IP limit checked live through Caddy: Redis key showed the client IP (Docker gateway locally), not Caddy's;
  a fake `X-Forwarded-For` from the client was ignored (Caddy replaces it).
- Secret checks done locally: image has no .env, history has no keys, none of the 5 real .env values found in
  `docker save` output; frontend bundle (VITE_API_URL from the shell env, which beats frontend/.env) has none either.
  Gotcha: my first image check word-split the values and reported false matches; compare whole values per variable.
- Backup/restore scripts tested against the real prod postgres container with a fake `aws` (local folder): counts match.
  Scripts read single values from .env with grep (never `source` it); BACKUP_BUCKET from the shell wins (for tests).
- Python's `Path.write_text` on Windows writes CRLF; `.gitattributes` forces LF for *.sh, Caddyfile, Dockerfile and
  the prod compose (CRLF bash scripts fail on Linux).
- `frontend/node_modules` was missing; `npm ci` restored it from the lockfile. `frontend/dist` currently holds a
  build for https://localhost: rebuild with the real URL before uploading.
- Tests: 239 passed (`pytest -q`, about 4 min).
- AWS part: follow docs/DEPLOY.md. Live prices checked 2026-12-19 (Mumbai): t3.small $0.0224/h, t3.micro $0.0112/h,
  gp3 $0.0912/GB-month, public IPv4 $0.005/h.
