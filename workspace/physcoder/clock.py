"""The session clock and the submissions so far. Claude Code shows the clock to the agent after every tool call (a
PostToolUse hook in the sandbox's .claude/settings.json runs this file), and `python -m physcoder.session status` prints it.
Only the standard library: the hook runs it with the system's python3.

The harness gives the session's start and limit in the environment: PHYSCODER_CLOCK_START (seconds since the epoch) and
PHYSCODER_CLOCK_LIMIT (seconds; absent when there's no limit). Without PHYSCODER_CLOCK_START there's no clock, and the hook says
nothing.

Submissions are logged in `runs/submissions.tsv`, one row each (`physcoder.submit` writes them): n, time, e, total_s, counts
("yes", or "over_budget" for a run whose from-scratch time is over the budget), by (agent, baseline or harness), run
(the run folder, under runs/).

    python3 physcoder/clock.py --hook      # the hook's output: {"hookSpecificOutput": {..., "additionalContext": <the line>}}
"""
from __future__ import annotations

import csv
import fcntl
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LOG = "submissions.tsv"
COLUMNS = ["n", "time", "e", "total_s", "counts", "by", "run"]


def submissions(runs: Path) -> list[dict]:
    """The logged submissions under `runs`, oldest first, with n an int and e a float."""
    path = Path(runs) / LOG
    if not path.exists():
        return []
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    return [{**r, "n": int(r["n"]), "e": float(r["e"])} for r in rows]


def best(runs: Path) -> dict | None:
    """The best submission that counts: the highest E, the earliest on a tie; None if there's none."""
    counted = [r for r in submissions(runs) if r["counts"] == "yes"]
    return max(counted, key=lambda r: (r["e"], -r["n"])) if counted else None


def log(runs: Path, e: float, total_s: float | None, counts: str, by: str, run: str) -> dict:
    """Append a submission to `runs/submissions.tsv` and return its row; numbered under a lock, so two at once can't
    take the same number."""
    path = Path(runs) / LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        done = submissions(runs)
        row = {"n": (done[-1]["n"] if done else 0) + 1, "time": datetime.now().astimezone().isoformat(timespec="seconds"),
               "e": f"{e:.6f}", "total_s": "" if total_s is None else f"{total_s:.1f}", "counts": counts, "by": by,
               "run": run}
        new = not path.exists()
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, COLUMNS, delimiter="\t", quoting=csv.QUOTE_NONE, lineterminator="\n")
            if new:
                writer.writeheader()
            writer.writerow(row)
    return {**row, "e": float(row["e"])}


def scored_line(runs: Path, now: float) -> str:
    """What the submissions are so far, in a sentence."""
    done = submissions(runs)
    if not done:
        return "No submission yet."
    top = best(runs)
    ago = (now - datetime.fromisoformat(done[-1]["time"]).timestamp()) / 60
    head = (f"Best submission so far: E {top['e']:.4f} (submission {top['n']}, run {top['run']})" if top
            else "No submission within the budget yet")
    return f"{head}; {len(done)} made, the last {ago:.0f} min ago."


def time_line(now: float | None = None) -> str | None:
    """The session's time used and left, or None with no clock."""
    start = os.environ.get("PHYSCODER_CLOCK_START")
    if not start:
        return None
    now = time.time() if now is None else now
    used = (now - float(start)) / 60
    limit = os.environ.get("PHYSCODER_CLOCK_LIMIT")
    text = f"Session clock: {used:.0f} min used"
    return text + (f" of {float(limit) / 60:.0f}, {max(float(limit) / 60 - used, 0):.0f} min left." if limit else ".")


def line(repo: Path = REPO, now: float | None = None) -> str | None:
    """The clock line, with the submissions so far, or None with no clock."""
    now = time.time() if now is None else now
    text = time_line(now)
    if text is None:
        return None
    return text + " " + scored_line(Path(repo) / "runs", now)


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    try:
        text = line()
    except Exception:                                       # nor must a clock
        text = None
    if not text:
        return
    if "--hook" in argv:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": text}}))
    else:
        print(text)


if __name__ == "__main__":
    main()
