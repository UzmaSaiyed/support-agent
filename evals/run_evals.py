"""Run the scripted eval conversations against the real bot and write evals/report.md.

    python -m evals.run_evals --limit 5                 # try 5 cases first (run name "latest")
    python -m evals.run_evals                           # same run: resumes, does the rest
    python -m evals.run_evals --run baseline            # a named run (keep it for before/after)
    python -m evals.run_evals --run baseline --fresh    # throw that run's results away, start over
    python -m evals.run_evals --only refund-full-approved,handoff-angry
    python -m evals.run_evals --category safety
    python -m evals.run_evals --rpm 5                   # slower pacing if you still get 429s

Free-tier friendly:
- Pacing: at most --rpm LLM requests per minute per model (LangChain InMemoryRateLimiter).
- 429 / 503: the case is retried after the wait the API asks for (or 20 s, 40 s, 80 s).
- Daily quota used up: the run stops cleanly; every finished case is saved.
- Resume: run the same command again; finished cases are skipped. --limit N = at most N MORE cases.

Uses its OWN database (shopdb_eval, reseeded before every case) and its own MCP tool server,
so your dev data in shopdb is never touched.

Langfuse: traces are sent when LANGFUSE_* keys are set (--no-trace to skip). Every trace is tagged
"eval", "run:<run>", "case:<case id>", "category:<category>"; session = the case's thread id.
Each case's traces get the score eval_pass (1 = pass, 0 = fail; API-error cases: none).
Failed cases print (and the report shows) a link to their trace.
"""
import argparse
import contextlib
import io
import logging
import os
import sys

from scripts.dev_env import create_database_if_missing, free_port, sibling_database_url, start_mcp_server

EXIT_OK, EXIT_STOPPED, EXIT_INTERRUPTED = 0, 2, 130


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the scripted eval conversations.")
    p.add_argument("--run", default="latest", help="run name; results go to evals/results/<run>.jsonl")
    p.add_argument("--limit", type=int, help="run at most N cases that are not done yet")
    p.add_argument("--only", help="comma-separated case ids")
    p.add_argument("--category", help="only this category (orders, refunds, general, handoff, safety)")
    p.add_argument("--rpm", type=float, default=10, help="max LLM requests per minute per model (0 = no pacing)")
    p.add_argument("--max-retries", type=int, default=3, help="retries per case on 429/503")
    p.add_argument("--fresh", action="store_true", help="delete this run's results first")
    p.add_argument("--note", help="what changed in this run, e.g. 'router prompt: injection != angry'")
    p.add_argument("--no-trace", action="store_true",
                   help="don't send traces to Langfuse (default: send them when the keys are set)")
    args = p.parse_args(argv)
    if not args.run.replace("-", "").replace("_", "").isalnum():
        p.error("--run may only contain letters, digits, - and _")
    return args


def setup_environment(args: argparse.Namespace) -> int:
    """Point everything at the eval database / own MCP server. MUST run before importing `app`
    (app/config.py reads the environment once, on import). Returns the MCP server port."""
    from sqlalchemy import make_url

    url = sibling_database_url("EVAL_DATABASE_URL", "_eval")
    name = make_url(url).database
    if not name.endswith("_eval"):
        # Safety net: every case RESEEDS (wipes) this database. Never let that hit shopdb.
        sys.exit(f"Refusing to run evals: database name must end in _eval ({name})")
    create_database_if_missing(url)
    os.environ["DATABASE_URL"] = url

    port = free_port()
    os.environ["MCP_SERVER_URL"] = f"http://127.0.0.1:{port}/mcp"
    os.environ["LLM_REQUESTS_PER_MINUTE"] = str(args.rpm) if args.rpm > 0 else ""
    if args.no_trace:
        os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
    return port


def select_cases(cases, args):
    if args.only:
        wanted = {c.strip() for c in args.only.split(",") if c.strip()}
        unknown = wanted - {c.id for c in cases}
        if unknown:
            sys.exit(f"Unknown case ids: {', '.join(sorted(unknown))}")
        cases = [c for c in cases if c.id in wanted]
    if args.category:
        cases = [c for c in cases if c.category == args.category]
    return cases


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    port = setup_environment(args)

    # Only NOW import the app (it reads the environment set above).
    from app import mcp_client
    from app.config import settings
    from app.db.database import engine
    from app.graph.builder import build_graph, postgres_checkpointer
    from app.observability import flush_tracing
    from evals import results, runner
    from evals.cases import load_cases
    from evals.report import write_report
    from scripts import seed_db

    assert engine.url.database.endswith("_eval"), f"evals are connected to {engine.url.database}!"

    # App warnings (each failed LLM call, with tracebacks) go to a log file, so the console
    # shows only progress. Read it when something looks wrong.
    results.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_file = results.RESULTS_DIR / f"{args.run}.log"
    logging.basicConfig(level=logging.WARNING, filename=log_file, encoding="utf-8",
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    all_cases = load_cases()
    if args.fresh:
        results.delete_run(args.run)
    done = results.load_results(args.run)
    todo = results.pending_cases(select_cases(all_cases, args), done)
    if args.limit is not None:
        todo = todo[: args.limit]

    old_meta = results.read_meta(args.run)
    if old_meta and old_meta.get("llm_model") != settings.llm_model:
        print(f"Note: this run started with {old_meta.get('llm_model')}; resuming with a different model "
              "mixes results. Use a new --run name for a clean comparison.")
    finished = sum(1 for c in all_cases if results.is_done(c, done.get(c.id)))
    print(f"Run '{args.run}': {finished}/{len(all_cases)} cases done, {len(todo)} to run now "
          f"(pacing {args.rpm or 'off'} req/min per model). DB: {engine.url.database}. Log: {log_file}")
    print(f"Langfuse tracing: {'ON (tags: eval, run:' + args.run + ', case:<id>; score eval_pass)' if settings.langfuse_enabled else 'off'}")
    if not todo:
        write_report(args.run, total_cases=len(all_cases))
        print("Nothing to run. Report: evals/report.md")
        return EXIT_OK

    def reseed() -> None:
        # seed_db prints example orders; keep the eval output readable.
        with contextlib.redirect_stdout(io.StringIO()):
            seed_db.main()

    code = EXIT_OK
    mcp = None
    try:
        reseed()  # the first case needs tables before the MCP server and checkpointer start
        mcp = start_mcp_server(port)
        with postgres_checkpointer() as checkpointer:
            graph = build_graph(checkpointer)
            results.write_meta(args.run, runner.run_meta(old_meta, args.rpm or None, args.note))
            runner.run_cases(graph, args.run, todo, reseed=reseed, max_retries=args.max_retries)
    except runner.StopRun as exc:
        print(f"\nSTOPPED: {exc}")
        code = EXIT_STOPPED
    except KeyboardInterrupt:
        print(f"\nInterrupted. Finished cases are saved; continue with: python -m evals.run_evals --run {args.run}")
        code = EXIT_INTERRUPTED
    except mcp_client.MCPServerUnavailable as exc:
        print(f"\nMCP server problem: {exc}")
        code = EXIT_STOPPED
    finally:
        if mcp is not None:
            mcp.terminate()
            mcp.wait(timeout=10)
        flush_tracing()
        if meta := results.read_meta(args.run):
            results.write_meta(args.run, runner.run_meta(meta, args.rpm or None))  # updated_at

    path = write_report(args.run, total_cases=len(all_cases))
    from evals.report import summarize

    s = summarize(list(results.load_results(args.run).values()))
    print(f"\nRun '{args.run}': pass rate {s.pass_rate} ({s.passed}/{s.scored}), resolution without handoff "
          f"{s.resolution_rate}, avg cost per ticket ${s.avg_cost:.6f}, API errors {s.errors}.")
    print(f"Report: {path}")
    return code


if __name__ == "__main__":
    sys.exit(main())
