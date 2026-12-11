"""One agent session on one video: the driver.

    python tools/session.py run <name> --video 3 --cache-root <built>/cache --session-timeout 3600 \\
        --agent claude-code --model qwen3.8-flash-next --effort medium --backend vllm
    python tools/session.py run <name> --agent scripted          # no model: a dry run

1. **The sandbox** (tools/new_sandbox.py): the ref's workspace/ as one commit, its permission rules and the clock hook.
2. **The baseline:** reconstruct.py as it is, run once by the harness and submitted (`by` baseline), so the session
   starts with a scored scene and a filled store.
3. **The session:** one agent process in the sandbox's repository (tools/agents/), with PHYSCODER_CLOCK_START and
   PHYSCODER_CLOCK_LIMIT, so the hook shows the time after every tool call; at the limit its whole process group is killed. It
   submits as it goes (every run that reaches submit() is a submission, `runs/submissions.tsv`).
4. **The finish:** the result is the best submission that counts (the highest E within the budget, the earliest on a
   tie, the baseline's included). Its code (`runs/<run>/code/`) is put back in the repository, after what the session
   left is kept in `session_end/`; `result.json` names it. Nothing is rerun.

A session that fails as infrastructure (Session.error other than the time limit: a rate limit, a login, the API) is
recorded as such, and the caller (data/eval.py) retries it in a new sandbox. Every step, with its time, goes into the
sandbox's manifest.json, and the session's log into agent/session.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "workspace", ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from tools import new_sandbox as sandboxes  # noqa: E402
from tools.agents import BACKENDS, Agent, ClaudeCode, Scripted, python_command  # noqa: E402
from tools.agents.base import TIMEOUT, run_limited  # noqa: E402
from physcoder import clock  # noqa: E402

EXIT_INFRASTRUCTURE = 3
"""The exit code of `tools/session.py run` when the session failed as infrastructure."""
CODE = ("reconstruct.py", "algorithm")
"""The method's files: what finish puts back from the best submission's run."""


class Steps:
    """The seconds each step took."""

    def __init__(self):
        self.seconds: dict[str, float] = {}

    @contextmanager
    def __call__(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] = round(self.seconds.get(name, 0.0) + time.perf_counter() - start, 3)


def settings_of(repo: Path) -> dict:
    return json.loads((repo / "experiment.json").read_text())


def baseline(base: Path, python=None) -> dict:
    """reconstruct.py as it stands, run by the harness and submitted as the baseline, within the kill time."""
    from physcoder import config
    repo, steps = base / "repo", Steps()
    kill = settings_of(repo).get("kill_s", config.EXPERIMENT["kill_s"])
    env = {**os.environ, "PHYSCODER_SUBMITTED_BY": "baseline"}
    for k in ("PHYSCODER_RUN_DIR", "PHYSCODER_CLOCK_START", "PHYSCODER_CLOCK_LIMIT", "PHYSCODER_VIDEO_ID", "PHYSCODER_CACHE_ROOT"):
        env.pop(k, None)
    with steps("baseline"), open(base / "baseline.log", "w") as out:
        code, timed_out = run_limited([*(python or python_command(None)), "reconstruct.py"], kill, cwd=repo, stdout=out,
                                      stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
    done = [r for r in clock.submissions(base / "runs") if r["by"] == "baseline"]
    return sandboxes.add_event(base, "baseline", exit_code=code, timed_out=timed_out, steps=steps.seconds,
                               submission=done[-1]["n"] if done else None, e=done[-1]["e"] if done else None)


def session(base: Path, agent: Agent, timeout: float | None) -> dict:
    """The agent's one session, to its end or its time limit."""
    repo, steps = base / "repo", Steps()
    (base / "agent").mkdir(exist_ok=True)
    before = len(clock.submissions(base / "runs"))
    with steps("session"):
        s = agent.run(repo, sandboxes.PROMPT, base / "agent" / "session.jsonl", None, timeout)
    made = clock.submissions(base / "runs")[before:]
    return sandboxes.add_event(base, "session", agent=agent.name, session=asdict(s), steps=steps.seconds,
                               submissions=[r["n"] for r in made], stopped_at_limit=s.error == TIMEOUT,
                               infrastructure=bool(s.error) and s.error != TIMEOUT)


def finish(base: Path) -> dict:
    """End at the best submission that counts: its code back in the repository, the session's own left in session_end/."""
    repo, runs, steps = base / "repo", base / "runs", Steps()
    top = clock.best(runs)
    with steps("finish"):
        if top is not None:
            end = base / "session_end"
            if end.exists():
                shutil.rmtree(end)
            end.mkdir()
            for name in CODE:
                if (repo / name).is_dir():
                    shutil.copytree(repo / name, end / name, ignore=shutil.ignore_patterns("__pycache__"))
                elif (repo / name).exists():
                    shutil.copy2(repo / name, end / name)
            code = runs / top["run"] / "code"
            for name in CODE if code.exists() else ():
                target = repo / name
                if target.is_dir():
                    shutil.rmtree(target)
                elif target.exists():
                    target.unlink()
                if (code / name).is_dir():
                    shutil.copytree(code / name, target)
                elif (code / name).exists():
                    shutil.copy2(code / name, target)
    result = {"submission": top and top["n"], "e": top and top["e"], "by": top and top["by"], "run": top and top["run"],
              "submissions": len(clock.submissions(runs))}
    (base / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    return sandboxes.add_event(base, "finish", **result, steps=steps.seconds)


def run(base: Path, agent: Agent, timeout: float | None, with_baseline: bool = True, python=None) -> str | None:
    """A sandbox's baseline, session and finish. Returns None, or the error of a session that failed as infrastructure."""
    manifest = sandboxes.read_manifest(base)
    sandboxes.write_manifest(base, {**manifest, "agent": agent.describe()})
    agent.prepare(base / "repo")
    if with_baseline:
        b = baseline(base, python)
        print(f"baseline: exit {b['exit_code']}, submission {b['submission']}, E {b['e']}", flush=True)
    s = session(base, agent, timeout)
    print(f"session: {s['session']['seconds']:.0f} s, {len(s['submissions'])} submissions"
          + (f", stopped: {s['session']['error']}" if s["session"]["error"] else ""), flush=True)
    if s["infrastructure"]:
        return s["session"]["error"]
    f = finish(base)
    print(f"finish: submission {f['submission']} ({f['by']}), E {f['e']}", flush=True)
    return None


def backend(a: argparse.Namespace) -> Agent:
    if a.agent == "claude-code":
        return ClaudeCode(a.model, None if a.effort == "none" else a.effort, backend=a.backend,
                          jailed=not a.no_jail)
    return Scripted()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="make a sandbox and run its baseline, session and finish")
    sandboxes.add_experiment_args(r)
    r.add_argument("--agent", choices=sorted(BACKENDS), default="claude-code")
    r.add_argument("--model")
    r.add_argument("--effort", default="medium", help="claude-code's --effort (none: leave it to the model)")
    r.add_argument("--backend", help="who serves the model (tools/agents/claude_code.py, ROUTES); default: the subscription")
    r.add_argument("--no-baseline", action="store_true")
    r.add_argument("--no-jail", action="store_true", help="run Claude Code unjailed, bound by the allow rules (dontAsk)")
    a = ap.parse_args(argv)
    if a.agent != "scripted" and not a.model:
        ap.error(f"--agent {a.agent} needs --model")
    settings = sandboxes.experiment_settings(a)
    repo = sandboxes.create(a.name, a.ref, a.video, settings, a.cache_root)
    print(f"sandbox: {repo.parent}", flush=True)
    error = run(repo.parent, backend(a), settings.get("session_timeout_s"), not a.no_baseline)
    if error:
        sys.exit(EXIT_INFRASTRUCTURE)


if __name__ == "__main__":
    main()
