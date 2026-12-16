# Multi-Agent Customer Support System (student project)

## About me
- I am an AI/ML student building this to learn and for my resume.
- My OS: Windows. Give terminal commands for this OS.
- I want to understand every step, not just get working code.

## The project
A support bot for a mock online store. A router agent sends each message to a specialist
agent (orders, refunds). Agents call real tools against a PostgreSQL database. Refunds
wait for human approval. Angry customers or repeated failures go to a human with a summary.
The full step-by-step plan is in `docs/PLAN.md`. Progress is tracked in `docs/PROGRESS.md`.

Tech stack: Python, LangGraph, LLM function calling, MCP server, PostgreSQL (SQLAlchemy),
Redis, FastAPI, React (Vite), Langfuse, pytest.

## How to work with me (follow every time)
1. Work on ONE step at a time, only the step I ask for. Never start the next step on your own.
2. Before writing code, read `docs/PLAN.md` (that step) and `docs/PROGRESS.md`.
3. Start the step with a short explanation in simple English:
   - What this step builds (2-3 lines)
   - Why we use this approach (and what the simpler/worse alternative would be)
   - New concepts in this step, each explained in 1-3 easy lines
   Keep it short. No filler text.
4. Write clean, commented code. Comments explain WHY, not just what.
5. Libraries like LangGraph, LangChain and MCP change fast. Check the installed version
   and its current docs before using an API. Pin exact versions in `requirements.txt`.
6. Run the code yourself. A step is done only when:
   - all tests in `tests/` pass (`pytest -q`), and
   - the step's "Done when" checks in `docs/PLAN.md` work.
   If something fails, fix it before telling me the step is done.
7. Never put secrets in code. Secrets go in `.env` (git-ignored). Keep `.env.example` updated
   with every new variable (with fake values).
8. At the end of the step, give me:
   - Files created/changed (one line each)
   - Exact commands for me to run and see it working
   - Concept recap: 3-5 bullets
   - 2 interview questions about this step, with short answers
9. At the end of every step, append that step's interview questions (at least 5, with short
   answers) to `docs/INTERVIEW_QUESTIONS.md`. This file is git-ignored.
   Then update `docs/PROGRESS.md` (mark step done, note anything important for later steps).
   If the step added anything not in `docs/PLAN.md` (feature, node, table, endpoint, env var,
   safety rule, design decision), add a short bullet to that step's "Added while building:" list
   in PLAN.md (after its "Done when" block). Fixes between steps go under the step they followed.
10. Git: ask me before committing. When I say yes, run `git add .` and
    `git commit -m "Step N: <short description>"`, then tell me to run `git push` myself.
    Never commit `.env` or `.venv/`. Do not add a Co-Authored-By line to commit messages.

## Project rules
- Money uses `Decimal`, never float.
- Business rules (refund policy, limits) are enforced in Python code, never only in the prompt.
  The LLM can be tricked; code can't.
- Every tool validates its inputs with Pydantic and returns structured results
  (dict with `ok: true/false`), never raises raw exceptions at the agent.
- Run scripts from the project root with `python -m ...`.
