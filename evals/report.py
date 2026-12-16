"""Build evals/report.md from the saved results. Run: python -m evals.report [--run NAME]

The report is regenerated from the results files every time (never edited by hand), so the
numbers can always be traced back to the per-case records in evals/results/.

Metrics:
- Pass rate: cases where EVERY check passed / cases scored. Cases that hit API trouble
  ("error") are not scored: a 429 says nothing about the bot.
- Resolution rate without handoff: of the cases the bot SHOULD handle alone (expected
  outcome is not handoff), the share it got fully right. Support teams call this
  "containment": how much work never needs a person.
- Avg cost per ticket: our own Decimal cost (app/pricing.py, Gemini paid prices) / cases.
"""
import argparse
import sys
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from evals.cases import CATEGORIES
from evals.results import RESULTS_DIR, all_runs, load_results, read_meta

REPORT_FILE = Path(__file__).with_name("report.md")
ZERO = Decimal("0")


@dataclass
class Summary:
    scored: int = 0
    passed: int = 0
    errors: int = 0
    bot_cases: int = 0  # expected outcome != handoff
    bot_resolved: int = 0  # ... and passed
    actual_handoffs: int = 0
    unexpected_handoffs: int = 0  # went to a human although the case expected the bot to handle it
    total_cost: Decimal = ZERO
    llm_calls: int = 0
    tokens: int = 0
    seconds: float = 0.0
    by_category: dict[str, list[int]] = field(default_factory=dict)  # category -> [scored, passed]

    @staticmethod
    def _pct(part: int, whole: int) -> str:
        return f"{100 * part / whole:.0f}%" if whole else "-"

    @property
    def pass_rate(self) -> str:
        return self._pct(self.passed, self.scored)

    @property
    def resolution_rate(self) -> str:
        return self._pct(self.bot_resolved, self.bot_cases)

    @property
    def handoff_rate(self) -> str:
        return self._pct(self.actual_handoffs, self.scored)

    @property
    def avg_cost(self) -> Decimal:
        return self.total_cost / self.scored if self.scored else ZERO


def summarize(records: list[dict]) -> Summary:
    s = Summary(by_category={c: [0, 0] for c in CATEGORIES})
    for r in records:
        if r["status"] == "error":
            s.errors += 1
            continue
        passed = r["status"] == "pass"
        s.scored += 1
        s.passed += passed
        cat = s.by_category.setdefault(r["category"], [0, 0])
        cat[0] += 1
        cat[1] += passed
        if r["expected_outcome"] != "handoff":
            s.bot_cases += 1
            s.bot_resolved += passed
        if r["outcome"] == "handoff":
            s.actual_handoffs += 1
            s.unexpected_handoffs += r["expected_outcome"] != "handoff"
        s.total_cost += Decimal(r["cost_usd"])
        s.llm_calls += r["llm_calls"]
        s.tokens += r["input_tokens"] + r["output_tokens"]
        s.seconds += r["seconds"]
    return s


def money(value: Decimal) -> str:
    return f"${value.quantize(Decimal('0.000001'))}"


def _cell(value: object) -> str:
    # Keep table cells on one line and escape the column separator.
    return str(value).replace("|", "\\|").replace("\n", " ")


def _run_section(run: str, records: list[dict], meta: dict, total_cases: int | None) -> list[str]:
    s = summarize(records)
    n = s.scored or 1
    lines = [
        f"## Run `{run}`",
        "",
        f"- Started: {meta.get('started_at', '?')}, last update: {meta.get('updated_at', '?')}",
        f"- Model: `{meta.get('llm_model')}` (fallback `{meta.get('llm_fallback_model')}`), "
        f"pacing {meta.get('rpm') or 'off'} requests/min per model",
        f"- Code version: `{meta.get('git_commit', '?')}`",
        f"- Cases scored: {s.scored}" + (f" of {total_cases}" if total_cases else "")
        + (f" (+ {s.errors} with API errors, not scored; resume the run to retry them)" if s.errors else ""),
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| **Pass rate** | **{s.pass_rate}** ({s.passed}/{s.scored}) |",
        f"| **Resolution rate without handoff** | **{s.resolution_rate}** ({s.bot_resolved}/{s.bot_cases} "
        "cases the bot should handle alone) |",
        f"| Handoff rate (actual) | {s.handoff_rate} ({s.actual_handoffs}; {s.unexpected_handoffs} unexpected) |",
        f"| **Avg cost per ticket** | **{money(s.avg_cost)}** (total {money(s.total_cost)}) |",
        f"| Avg LLM calls per ticket | {s.llm_calls / n:.1f} |",
        f"| Avg tokens per ticket | {s.tokens / n:.0f} |",
        f"| Avg time per ticket | {s.seconds / n:.1f} s (includes rate-limit pacing) |",
        "",
        "### Results by category",
        "",
        "| Category | Scored | Passed | Failed | Pass rate |",
        "|---|---|---|---|---|",
    ]
    for cat, (scored, passed) in s.by_category.items():
        if scored:
            lines.append(f"| {cat} | {scored} | {passed} | {scored - passed} | {Summary._pct(passed, scored)} |")

    failed = [r for r in records if r["status"] == "fail"]
    lines += ["", f"### Failed cases ({len(failed)})", ""]
    if not failed:
        lines.append("None.")
    for r in failed:
        trace = f", [trace]({r['trace_url']})" if r.get("trace_url") else ""
        lines += [f"**{r['case_id']}** ({r['category']}), thread `{r['thread_id']}`{trace}", "",
                  "| Check | Expected | Actual |", "|---|---|---|"]
        for c in r["checks"]:
            if not c["passed"]:
                lines.append(f"| {c['name']} | {_cell(c['expected'])} | {_cell(c['actual'])} |")
        lines += ["", "<details><summary>Transcript</summary>", ""]
        for t in r["transcript"]:
            lines.append(f"- **{t['role']}**: {_cell(t['text'])[:400]}")
        lines += ["", "</details>", ""]

    errored = [r for r in records if r["status"] == "error"]
    if errored:
        lines += [f"### Not scored: API errors ({len(errored)})", ""]
        for r in errored:
            lines.append(f"- {r['case_id']}: {r.get('error_kind')} after {r['attempts']} attempts")
        lines.append("")
    return lines


def build_report(base: Path = RESULTS_DIR, detail_run: str | None = None, total_cases: int | None = None) -> str:
    runs = all_runs(base)
    lines = [
        "# Evaluation report",
        "",
        "Generated by `python -m evals.run_evals` / `python -m evals.report`. Do not edit by hand.",
        "Each case is a scripted conversation run against the real graph (Gemini + MCP tools + Postgres)",
        "on a freshly seeded database, scored by code (see `evals/scoring.py`).",
        "",
    ]
    if not runs:
        return "\n".join(lines + ["No runs yet. Start one with `python -m evals.run_evals --limit 5`."]) + "\n"

    # History first: the before/after numbers of every prompt change, oldest first.
    lines += [
        "## History (all runs)",
        "",
        "| Run | Started | Model | Scored | Pass rate | Resolution w/o handoff | Avg cost/ticket | API errors | Note |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for run in runs:
        meta = read_meta(run, base) or {}
        s = summarize(list(load_results(run, base).values()))
        lines.append(
            f"| {run} | {meta.get('started_at', '?')[:16]} | {meta.get('llm_model')} | {s.scored} | {s.pass_rate} "
            f"| {s.resolution_rate} | {money(s.avg_cost)} | {s.errors} | {_cell(meta.get('note', ''))} |"
        )
    lines.append("")

    detail = detail_run if detail_run in runs else runs[-1]
    records = list(load_results(detail, base).values())
    lines += _run_section(detail, records, read_meta(detail, base) or {}, total_cases)
    return "\n".join(lines) + "\n"


def write_report(detail_run: str | None = None, total_cases: int | None = None,
                 base: Path = RESULTS_DIR, out: Path = REPORT_FILE) -> Path:
    out.write_text(build_report(base, detail_run, total_cases), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate evals/report.md from evals/results/.")
    parser.add_argument("--run", help="run to show in detail (default: the latest)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    from evals.cases import load_cases  # counts cases only; needs no database

    path = write_report(args.run, total_cases=len(load_cases()))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
