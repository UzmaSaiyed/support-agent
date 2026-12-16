"""Where eval results live, and how a stopped run is resumed.

One run = evals/results/<run>.jsonl (one JSON line per finished case) + <run>.meta.json.

Why JSON Lines + append after EVERY case: if the run stops (429 daily quota, Ctrl+C, laptop
sleeps), every finished case is already on disk. Re-running the same --run name reads the
file and only runs what is missing. Each line is written with flush + fsync, so a crash can
at worst cut the LAST line, which load_results() then skips.
"""
import json
import os
from pathlib import Path

from evals.cases import Case

RESULTS_DIR = Path(__file__).with_name("results")
DONE = ("pass", "fail")  # "error" (API trouble) is NOT done: resume retries it


def results_path(run: str, base: Path = RESULTS_DIR) -> Path:
    return base / f"{run}.jsonl"


def meta_path(run: str, base: Path = RESULTS_DIR) -> Path:
    return base / f"{run}.meta.json"


def append_result(run: str, record: dict, base: Path = RESULTS_DIR) -> None:
    base.mkdir(parents=True, exist_ok=True)
    path = results_path(run, base)
    # If a crash cut the last line off (no "\n" at the end), start on a NEW line; otherwise
    # this record would be glued to the broken one and lost with it.
    needs_newline = path.exists() and path.stat().st_size > 0 and not path.read_bytes().endswith(b"\n")
    with path.open("a", encoding="utf-8") as f:
        if needs_newline:
            f.write("\n")
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_results(run: str, base: Path = RESULTS_DIR) -> dict[str, dict]:
    """case_id -> its LATEST record (a retried case appears more than once in the file)."""
    path = results_path(run, base)
    if not path.exists():
        return {}
    latest = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # a line cut off by a crash: that case simply runs again
        latest[record["case_id"]] = record
    return latest


def is_done(case: Case, record: dict | None) -> bool:
    """Finished (pass/fail) AND for the same case definition. An edited case runs again."""
    return bool(record) and record.get("status") in DONE and record.get("fingerprint") == case.fingerprint()


def pending_cases(cases: list[Case], done: dict[str, dict]) -> list[Case]:
    return [c for c in cases if not is_done(c, done.get(c.id))]


def read_meta(run: str, base: Path = RESULTS_DIR) -> dict | None:
    path = meta_path(run, base)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def write_meta(run: str, meta: dict, base: Path = RESULTS_DIR) -> None:
    base.mkdir(parents=True, exist_ok=True)
    meta_path(run, base).write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def delete_run(run: str, base: Path = RESULTS_DIR) -> None:
    for path in (results_path(run, base), meta_path(run, base)):
        path.unlink(missing_ok=True)


def all_runs(base: Path = RESULTS_DIR) -> list[str]:
    """Run names, oldest first (by the start time in their meta file)."""
    if not base.exists():
        return []
    runs = []
    for path in base.glob("*.meta.json"):
        name = path.name.removesuffix(".meta.json")
        started = (read_meta(name, base) or {}).get("started_at", "")
        runs.append((started, name))
    return [name for _, name in sorted(runs)]
