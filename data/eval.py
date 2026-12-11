"""An evaluation: agents crossed over a built list's videos and repeats, one session each.

    python data/eval.py run configs/evals/<name>.toml     starts it, or resumes it; detaches itself
    python data/eval.py status <name>
    python data/eval.py derive <name>                     the tables, from what's stored; rerun any time

A replicate is one (agent, video, repeat): one sandbox, in which tools/session.py runs the baseline (reconstruct.py as
given, submitted), the agent's one session under its clock, and the finish at the best submission.

<PHYSCODER_EVAL_ROOT>/<name>/ holds config.json (the evaluation, frozen, with its one commit and the hashes of each Z and truth),
status.json (each replicate's state), logs/, and a sandbox per replicate. A replicate's sandbox is named without its case: the
agent can see its own path, and the case's name gives the scenario away. status.json and replicate.json say which case it is.

A runner holds a lock, so an evaluation has one, and runs detached, so it outlives the session that started it. Each replicate is a
process of its own, which dies with the runner. A resumed evaluation refuses a config or harness that differs, keeps the replicates
that are done, and starts the others again in a new sandbox (`__a<n>`), as it does a replicate that failed as infrastructure. A
runner starts no replicate once the checkout's harness differs from the commit, so run a long evaluation from a worktree of its own
if the checkout is being worked on: `git worktree add --detach <folder> HEAD`, and run data/eval.py from there.

Derive, for every submission of every replicate: its rollout over the whole clip (kept, so a new metric costs no simulation), its
metrics against the truth (data/metrics.py), in the sandbox's own `physcoder`; and per session, tokens, cost and time from its log.
"""
import argparse
import contextlib
import csv
import ctypes
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), os.environ.get("PHYSCODER_HARNESS") or str(ROOT / "workspace")]
from tools import configs  # noqa: E402

from physcoder import config  # noqa: E402

EVAL_ROOT = Path(os.environ.get("PHYSCODER_EVAL_ROOT", config.DATA_ROOT / "evals"))
BUILT = Path(os.environ.get("PHYSCODER_REMAKE_DATA", config.DATA_ROOT / "built"))
HARNESS = ("workspace", "tools", "configs/prices.toml")
"""What an evaluation pins to one commit: a change in any of these changes what a replicate is."""
FROZEN = ("evaluation",)
WORKTREE = "WORKTREE"
"""A harness_ref for tests: the working tree, uncommitted work included (tools/new_sandbox.py)."""
SAMPLE_S = 30
EXIT_INFRASTRUCTURE = 3


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True).stdout.strip()


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=1) + "\n")
    tmp.replace(path)


# --------------------------------------------------------------------------- #
# Expanding a config
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Replicate:
    """One (agent, video, repeat): one sandbox, or more if it has to be retried."""
    agent: str
    case: str
    video: int
    repeat: int

    @property
    def name(self) -> str:
        return f"{self.agent}__v{self.video:02d}__r{self.repeat}"

    def sandbox(self, attempt: int) -> str:
        return self.name + (f"__a{attempt}" if attempt else "")


def cases_of(built: Path) -> dict[int, str]:
    """A built list's videos: {its number in the list: its case}."""
    return {int(p.parent.name.split("_")[1]): json.loads(p.read_text())["case"] for p in sorted((built / "gt").glob("video_*/gt.json"))}


def chosen(wanted, cases: dict[int, str], where: str) -> dict[int, str]:
    """The videos `wanted` names ("all", or case names)."""
    if wanted == "all":
        return dict(cases)
    numbers = {case: n for n, case in cases.items()}
    unknown = sorted(set(wanted) - set(numbers))
    if unknown:
        raise SystemExit(f"{where}: no such case in this list: {unknown}")
    return {numbers[case]: case for case in wanted}


def expand(ev: configs.Evaluation, cases: dict[int, str]) -> list[Replicate]:
    out = []
    for agent in ev.agents:
        videos = chosen(ev.videos if agent.videos is None else agent.videos, cases, f"agent {agent.label}")
        for n, case in videos.items():
            out += [Replicate(agent.label, case, n, k) for k in range(ev.repeats)]
    return out


# --------------------------------------------------------------------------- #
# Freezing an evaluation
# --------------------------------------------------------------------------- #

def tree_hash(path: Path) -> str | None:
    """A hash of every file under `path`, names included; None if there's nothing there."""
    if not path.exists():
        return None
    total = hashlib.sha256()
    for p in sorted(path.rglob("*")) if path.is_dir() else [path]:
        if p.is_file():
            total.update(str(p.relative_to(path) if path.is_dir() else p.name).encode())
            total.update(hashlib.sha256(p.read_bytes()).digest())
    return total.hexdigest()


def input_hashes(built: Path, replicates: list[Replicate]) -> dict:
    """Per video, a hash of its Z and its truth, and of the case's files that richer truth can be derived from: a rebuilt truth is
    a new version."""
    out = {}
    for n, case in sorted({(r.video, r.case) for r in replicates}):
        video = f"video_{n:05d}"
        source = built.parent.parent / "cases" / case
        out[video] = {"case": case, "gt": tree_hash(built / "gt" / video), "cache": tree_hash(built / "cache" / video),
                      **{f"source_{f}": tree_hash(source / f) for f in ("sim.npz", "build.json", "depth")}}
    return out


def versions() -> dict:
    """What a sandbox's results depend on besides the harness."""
    from tools.agents.claude_code import find_claude
    out = {}
    with contextlib.suppress(SystemExit, OSError, subprocess.SubprocessError):
        out["claude_code"] = subprocess.run([find_claude(), "--version"], capture_output=True, text=True, timeout=60).stdout.strip()
    with contextlib.suppress(ImportError):
        import mujoco
        out["mujoco"] = mujoco.__version__
    return out


def resolved(ev: configs.Evaluation) -> dict:
    """The parts of an evaluation a resume must find unchanged."""
    return json.loads(json.dumps({"evaluation": asdict(ev)}))


def dirty_harness() -> list[str]:
    return git("status", "--porcelain", "--", *HARNESS).splitlines()


def harness_changes(commit: str) -> str:
    """What differs in this checkout from an evaluation's commit. A sandbox's workspace comes from the commit, but the process that drives
    it imports this checkout's tools/, so an edit here would change the replicates that start after it."""
    return "" if commit == WORKTREE else git("diff", "--name-only", commit, "--", *HARNESS)


def freeze(ev: configs.Evaluation, root: Path) -> dict:
    """Pin the evaluation on first start; on a resume, refuse whatever differs from what was pinned."""
    built = BUILT / ev.set
    cases = cases_of(built)
    if not cases:
        raise SystemExit(f"nothing built at {built}")
    replicates = expand(ev, cases)
    path = root / "config.json"
    frozen = json.loads(path.read_text()) if path.exists() else None
    if frozen is None and ev.harness_ref != WORKTREE and dirty_harness():
        raise SystemExit("the harness has uncommitted changes, so no commit describes it:\n" + "\n".join(dirty_harness()))
    now_resolved = resolved(ev)
    hashes = input_hashes(built, replicates)
    if frozen is None:
        commit = WORKTREE if ev.harness_ref == WORKTREE else git("rev-parse", f"{ev.harness_ref}^{{commit}}")
        frozen = {**now_resolved, "commit": commit, "created": now(), "versions": versions(), "hashes": hashes,
                  "replicates": [asdict(r) for r in replicates]}
        root.mkdir(parents=True, exist_ok=True)
        write_json(path, frozen)
        return frozen
    for key in FROZEN:
        if frozen[key] != now_resolved[key]:
            raise SystemExit(f"{ev.name}: its {key} differ from what it started with ({path}); start a new evaluation, or "
                             f"restore them:\n was {json.dumps(frozen[key])}\n now {json.dumps(now_resolved[key])}")
    if frozen["hashes"] != hashes:
        changed = sorted(v for v in hashes if hashes[v] != frozen["hashes"].get(v))
        raise SystemExit(f"{ev.name}: the inputs of {changed} have changed since it started; a changed truth is a new evaluation")
    changed = harness_changes(frozen["commit"])
    if changed:
        raise SystemExit(f"{ev.name}: the harness differs from the commit it started with, {frozen['commit'][:12]}; check that "
                         f"out, or start a new evaluation:\n{changed}")
    return frozen


# --------------------------------------------------------------------------- #
# What it has spent
# --------------------------------------------------------------------------- #

def events_of(base: Path, kind: str) -> list[dict]:
    """A sandbox's events of one kind, from its manifest."""
    path = base / "manifest.json"
    if not path.exists():
        return []
    return [e for e in json.loads(path.read_text()).get("events", []) if e["kind"] == kind]


def spend(root: Path, status: dict | None = None) -> dict:
    """USD so far, from each session's tokens and configs/prices.toml, over every sandbox, a retried replicate's abandoned ones
    included. A session killed before its result row has unknown usage, and a model with no price adds nothing, so both are counted."""
    table = configs.prices()
    current = {r["sandbox"] for r in (status or {}).get("replicates", {}).values() if r.get("sandbox")}
    out = {"usd": 0.0, "abandoned_usd": 0.0, "unknown_sessions": 0, "unpriced": []}
    for path in sorted(root.glob("*/manifest.json")):
        for event in events_of(path.parent, "session"):
            models = event["session"].get("models")
            if models is None:
                out["unknown_sessions"] += 1
                continue
            for model, usage in models.items():
                usd = configs.cost(usage, model, table)
                if usd is None:
                    out["unpriced"] = sorted({*out["unpriced"], model})
                    continue
                out["usd"] += usd
                if status is not None and path.parent.name not in current:
                    out["abandoned_usd"] += usd
    return out


# --------------------------------------------------------------------------- #
# One replicate, in a process of its own
# --------------------------------------------------------------------------- #

def die_with_the_runner() -> None:
    """This process is signalled when its parent dies, and then stops everything in its process group, so a killed runner leaves
    nothing holding the GPU."""
    signal.signal(signal.SIGTERM, lambda *_: os.killpg(0, signal.SIGKILL))
    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)            # PR_SET_PDEATHSIG
    if os.getppid() == 1:
        os.killpg(0, signal.SIGKILL)


def gpu() -> tuple[float, float, float] | None:
    """(utilisation %, memory used MiB, memory free MiB), or None without a GPU to ask. The GPU is CUDA_VISIBLE_DEVICES's first,
    if set (nvidia-smi ignores that variable), so that other GPUs can serve the model."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    try:
        out = subprocess.run(["nvidia-smi", *(["-i", visible] if visible else []),
                              "--query-gpu=utilization.gpu,memory.used,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30, check=True).stdout
        return tuple(float(x) for x in out.splitlines()[0].split(","))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


class Load(threading.Thread):
    """The machine's load and GPU use while a replicate runs: wall clock depends on them."""

    def __init__(self):
        super().__init__(daemon=True)
        self.samples = []

    def run(self):
        while True:
            self.samples.append((os.getloadavg()[0], *((gpu() or (None, None, None))[:2])))
            time.sleep(SAMPLE_S)

    def means(self) -> dict:
        mean = lambda k: (lambda v: round(sum(v) / len(v), 2) if v else None)([s[k] for s in self.samples if s[k] is not None])
        return {"load_mean": mean(0), "gpu_util_mean": mean(1), "gpu_memory_mib_mean": mean(2), "load_samples": len(self.samples)}


def record(base: Path, r: Replicate, sandbox: str, started: str, error: str | None, load: Load) -> None:
    """replicate.json: the step timings, the result, and whether the session failed as infrastructure."""
    if not base.exists():
        return
    sessions, finishes, baselines = events_of(base, "session"), events_of(base, "finish"), events_of(base, "baseline")
    write_json(base / "replicate.json", {
        **asdict(r), "replicate": r.name, "sandbox": sandbox, "started": started, "ended": now(), "error": error,
        "baseline": baselines[-1] if baselines else None, "result": finishes[-1] if finishes else None,
        "stopped_at_limit": bool(sessions and sessions[-1]["stopped_at_limit"]),
        "infrastructure": [s["session"]["error"] for s in sessions if s["infrastructure"]],
        "steps": {e["kind"]: e.get("steps") for e in (*baselines, *sessions, *finishes)}, **load.means()})


def run_replicate(name: str, replicate_name: str, sandbox: str) -> int:
    die_with_the_runner()
    os.environ["PHYSCODER_SANDBOXES"] = str(EVAL_ROOT / name)            # read when the tools are imported
    from tools import new_sandbox, session
    from tools.agents import ClaudeCode, Scripted
    config = json.loads((EVAL_ROOT / name / "config.json").read_text())
    ev = config["evaluation"]
    r = next(Replicate(**x) for x in config["replicates"] if Replicate(**x).name == replicate_name)
    spec = next(configs.checked(configs.AgentSpec, a, "config.json") for a in ev["agents"]
                if configs.checked(configs.AgentSpec, a, "config.json").label == r.agent)
    base, started, load = EVAL_ROOT / name / sandbox, now(), Load()
    load.start()
    error = "the driver stopped"
    try:
        new_sandbox.create(sandbox, config["commit"], r.video,
                           {k: ev[k] for k in ("budget_s", "kill_s", "session_timeout_s")},
                           cache_root=BUILT / ev["set"] / "cache")
        if spec.harness == "scripted":
            agent = Scripted()
        else:
            agent = ClaudeCode(spec.model, spec.effort, backend=spec.backend)
        error = session.run(base, agent, ev["session_timeout_s"], with_baseline=ev["baseline"])
        return EXIT_INFRASTRUCTURE if error else 0
    finally:
        record(base, r, sandbox, started, error, load)


# --------------------------------------------------------------------------- #
# The runner
# --------------------------------------------------------------------------- #

class Status:
    """status.json: each replicate's state (pending, running, done, or failed and why) and its attempts. Only the runner writes it."""

    def __init__(self, root: Path, replicates: list[Replicate]):
        self.root, self.lock = root, threading.Lock()
        path = root / "status.json"
        self.doc = json.loads(path.read_text()) if path.exists() else {"replicates": {}}
        for r in replicates:
            self.doc["replicates"].setdefault(r.name, {"state": "pending", "case": r.case, "video": r.video, "sandbox": None,
                                                       "why": None, "attempts": []})

    def save(self) -> None:
        write_json(self.root / "status.json", self.doc)

    def of(self, r: Replicate) -> dict:
        return self.doc["replicates"][r.name]

    def update(self, r: Replicate, **fields) -> None:
        with self.lock:
            self.of(r).update(fields)
            self.save()

    def end_attempt(self, r: Replicate, error: str | None) -> None:
        with self.lock:
            attempt = self.of(r)["attempts"][-1]
            attempt.update(ended=now(), error=error)
            self.save()

    def recover(self) -> None:
        """What a dead runner left running was interrupted. What was held for lack of retries gets them again on a resume."""
        for doc in self.doc["replicates"].values():
            if doc["state"] == "running":
                doc["attempts"][-1].update(ended=now(), error="interrupted")
                doc.update(state="pending", why="interrupted")
            elif doc["state"] == "failed":
                doc.update(state="pending")
        self.save()


def wait_for_gpu(need_gb: float) -> None:
    """Hold until the GPU has `need_gb` free: the GPU is shared, and a step or E runs out of memory otherwise."""
    while (free := gpu()) is not None and free[2] < need_gb * 1024:
        print(f"{now()} waiting for {need_gb} GB of GPU memory: {free[2] / 1024:.1f} GB free", flush=True)
        time.sleep(60)


def attempt_replicate(name: str, r: Replicate, sandbox: str, root: Path) -> tuple[int, str | None]:
    """A process for the replicate: (exit code, why it failed)."""
    log = root / "logs" / f"{sandbox}.log"
    with open(log, "a") as out:
        process = subprocess.Popen([sys.executable, __file__, "_replicate", name, r.name, sandbox], stdin=subprocess.DEVNULL,
                                   stdout=out, stderr=subprocess.STDOUT, start_new_session=True, cwd=ROOT)
        code = process.wait()
    if code == 0:
        return 0, None
    path = root / sandbox / "replicate.json"
    why = json.loads(path.read_text()).get("error") if path.exists() and path.read_text().strip() else None
    if why == "the driver stopped" or why is None:                   # not a failed session: the driver's own last words say why
        tail = [line for line in log.read_text().splitlines() if line.strip()][-3:]
        why = f"the driver stopped, exit {code}: " + " / ".join(tail)[-400:]
    return code, why


def work(name: str, r: Replicate, ev: dict, commit: str, root: Path, status: Status) -> None:
    for _ in range(ev["retries"] + 1):
        if ev["max_usd"] is not None and spend(root)["usd"] >= ev["max_usd"]:
            status.update(r, state="pending", why="max_usd reached")
            return
        changed = harness_changes(commit)
        if changed:
            status.update(r, state="pending", why=f"not started: the harness has changed since {commit[:12]}: " + changed.replace("\n", ", "))
            return
        wait_for_gpu(ev["gpu_free_gb"])
        sandbox = r.sandbox(len(status.of(r)["attempts"]))
        with status.lock:
            status.of(r).update(state="running", sandbox=sandbox, why=None)
            status.of(r)["attempts"].append({"sandbox": sandbox, "started": now(), "ended": None, "error": None})
            status.save()
        code, why = attempt_replicate(name, r, sandbox, root)
        status.end_attempt(r, why)
        if code == 0:
            status.update(r, state="done", why=None)
            return
        status.update(r, state="failed", why=why)
        print(f"{now()} {sandbox}: {why}", flush=True)
        time.sleep(ev["retry_wait_s"])


def take_lock(root: Path):
    """The evaluation's lock, or None if a runner holds it. It goes with the process that holds it, however that dies."""
    handle = open(root / "runner.lock", "a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return handle
    except BlockingIOError:
        handle.close()
        return None


def runner(name: str) -> None:
    root = EVAL_ROOT / name
    held = take_lock(root)
    if held is None:
        raise SystemExit(f"{name} already has a runner")
    config = json.loads((root / "config.json").read_text())
    ev, replicates = config["evaluation"], [Replicate(**x) for x in config["replicates"]]
    status = Status(root, replicates)
    status.recover()
    status.doc["runner"] = {"pid": os.getpid(), "started": now(), "ended": None}
    status.save()
    (root / "logs").mkdir(exist_ok=True)
    todo = [r for r in replicates if status.of(r)["state"] != "done"]
    print(f"{now()} runner {os.getpid()}: {len(todo)} of {len(replicates)} replicates to run, {ev['workers']} at a time", flush=True)
    with ThreadPoolExecutor(ev["workers"]) as pool:
        for future in [pool.submit(work, name, r, ev, config["commit"], root, status) for r in todo]:
            future.result()
    status.doc["runner"]["ended"] = now()
    status.save()
    print(f"{now()} runner {os.getpid()}: finished", flush=True)


def start(config_path: Path) -> None:
    ev = configs.evaluation(config_path)
    root = EVAL_ROOT / ev.name
    root.mkdir(parents=True, exist_ok=True)
    held = take_lock(root)
    if held is None:
        raise SystemExit(f"{ev.name} already has a runner")
    frozen = freeze(ev, root)
    free = gpu()
    if free is not None and free[2] < ev.gpu_free_gb * 1024:
        raise SystemExit(f"the GPU has {free[2] / 1024:.1f} GB free, and this evaluation asks for {ev.gpu_free_gb} GB; something else is "
                         "using it (nvidia-smi)")
    held.close()
    (root / "logs").mkdir(exist_ok=True)
    with open(root / "logs" / "runner.log", "a") as log:
        process = subprocess.Popen([sys.executable, __file__, "_runner", ev.name], stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True, cwd=ROOT)
    print(f"{ev.name}: {len(frozen['replicates'])} replicates at {str(frozen['commit'])[:12]}, runner {process.pid}, in {root}\n"
          f"Follow it with: python data/eval.py status {ev.name}")


def submissions_of(base: Path) -> list[dict]:
    """A sandbox's submissions (runs/submissions.tsv, as physcoder.clock writes it), oldest first, with n an int and e a float. Read
    here, not through physcoder, so that a derive process imports only the sandbox's own physcoder."""
    path = base / "runs" / "submissions.tsv"
    if not path.exists():
        return []
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    return [{**r, "n": int(r["n"]), "e": float(r["e"])} for r in rows]


def show_status(name: str) -> None:
    root = EVAL_ROOT / name
    if not (root / "config.json").exists():
        raise SystemExit(f"no evaluation {root}")
    config = json.loads((root / "config.json").read_text())
    replicates = [Replicate(**x) for x in config["replicates"]]
    status = Status(root, replicates).doc
    held = take_lock(root)
    if held is None:
        running = f"runner {status.get('runner', {}).get('pid')} is running"
    else:
        running = "no runner"
        held.close()
    docs = status["replicates"]
    counts = {s: sum(d["state"] == s for d in docs.values()) for s in ("pending", "running", "done", "failed")}
    cost = spend(root, status)
    limit = config["evaluation"]["max_usd"]
    print(f"{name}: at {str(config['commit'])[:12]}; {running}; " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    print(f"spent ${cost['usd']:.2f}" + (f" of ${limit:.2f}" if limit is not None else "") + f", ${cost['abandoned_usd']:.2f} of it on "
          f"abandoned attempts; {cost['unknown_sessions']} sessions with unknown usage" +
          (f"; no price for {cost['unpriced']}" if cost["unpriced"] else ""))
    for r in replicates:
        d = docs[r.name]
        done = submissions_of(root / d["sandbox"]) if d["sandbox"] else []
        base = [s["e"] for s in done if s["by"] == "baseline"]
        counted = [s["e"] for s in done if s["counts"] == "yes"]
        print(f"  {d['state']:8s} {r.name:40s} attempts {len(d['attempts'])}  submissions {len(done)}  "
              f"baseline E {f'{base[0]:.3f}' if base else '-'}  best E {f'{max(counted):.3f}' if counted else '-'}"
              + (f"  {d['why']}" if d["why"] else ""))


# --------------------------------------------------------------------------- #
# Deriving the tables: nothing derived is the only copy of anything
# --------------------------------------------------------------------------- #

def write_table(path: Path, header: tuple, rows: list) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def read_table(path: Path) -> list[dict]:
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def session_rows(base: Path) -> tuple[list, list, dict]:
    """A sandbox's usage and time rows, from its session's log and its manifest, and what the log says about the session. A killed
    session has no totals, so it has what its requests' rows give: its output, if it isn't known, is left empty rather than counted
    as 0."""
    from tools.agents import LOG_READERS
    from tools.agents.base import union_seconds
    usage, times, about = [], [], {}
    for event in events_of(base, "baseline") + events_of(base, "finish"):
        times += [(base.name, step, seconds) for step, seconds in (event.get("steps") or {}).items()]
    for event in events_of(base, "session"):
        times.append((base.name, "session", event["steps"]["session"]))
        reader = LOG_READERS.get(event.get("agent"))
        log = reader(base / "agent" / "session.jsonl") if reader else None
        if log is None:
            continue
        session = log.id or event["session"].get("id")
        if log.totals is not None:
            models = {m: asdict(u) for m, u in log.totals.items()}
            times.append((base.name, "llm", round(log.api_seconds_total, 3)))
        else:
            models = {m: asdict(u) for m, u in log.requests.items()}
            for u in models.values():
                if not log.output_known:
                    u["output_tokens"] = ""
        for model, u in models.items():
            usage += [(base.name, session, model, configs.TOKEN_TYPES[k], tokens) for k, tokens in u.items()]
        finished = [c for c in log.tools if c.end is not None]
        method = union_seconds([(c.start, c.end) for c in finished if c.method])
        times.append((base.name, "method_runs", round(method, 3)))
        times.append((base.name, "other_tools", round(union_seconds([(c.start, c.end) for c in finished]) - method, 3)))
        about = {"compactions": log.compactions, "requests": log.n_requests, "long_prompts": log.n_long_prompts,
                 "usage_complete": log.totals is not None or log.output_known}
    return usage, times, about


def derive_sandbox(name: str, sandbox: str) -> int:
    """The registered metrics of every submission of a sandbox, in its own `physcoder` (PHYSCODER_HARNESS), into derived/<sandbox>/submissions.tsv.
    A rollout is kept beside it, so a new metric costs no simulation."""
    root = EVAL_ROOT / name
    sys.path.insert(0, str(ROOT / "data"))
    import metrics
    config = json.loads((root / "config.json").read_text())
    replicate = next(r for r in map(lambda x: Replicate(**x), config["replicates"]) if sandbox.startswith(r.name))
    truth = metrics.Truth.load(BUILT / config["evaluation"]["set"] / "gt" / f"video_{replicate.video:05d}")
    out = root / "derived" / sandbox
    out.mkdir(parents=True, exist_ok=True)
    rows, failed = [], 0
    for s in submissions_of(root / sandbox):
        scene = root / sandbox / "runs" / s["run"] / "reconstruction.pkl"
        kept = out / f"s{s['n']}.rollout.npz"
        try:
            rollout = metrics.Rollout.load(kept) if kept.exists() else metrics.simulate(truth, scene)
            if not kept.exists():
                rollout.save(kept)
            rows += [(sandbox, s["n"], s["by"], *row) for row in metrics.score(rollout, truth)]
        except Exception as error:
            failed += 1
            print(f"{sandbox} submission {s['n']}: no metrics: {type(error).__name__}: {error}", flush=True)
        rows.append((sandbox, s["n"], s["by"], "E", "seen", s["e"]))
    write_table(out / "submissions.tsv", ("sandbox", "submission", "by", "metric", "window", "value"), rows)
    return 1 if failed else 0


def derive(name: str) -> None:
    root = EVAL_ROOT / name
    if not (root / "config.json").exists():
        raise SystemExit(f"no evaluation {root}")
    config = json.loads((root / "config.json").read_text())
    status = json.loads((root / "status.json").read_text())["replicates"]
    usage, times, results, listed, failures = [], [], [], [], 0
    for r in map(lambda x: Replicate(**x), config["replicates"]):
        doc = status[r.name]
        for attempt in doc["attempts"]:
            sandbox = attempt["sandbox"]
            base = root / sandbox
            if not (base / "manifest.json").exists():
                continue
            u, t, about = session_rows(base)
            usage += u
            times += t
            current = sandbox == doc["sandbox"] and doc["state"] == "done"
            done = submissions_of(base)
            listed += [(r.name, sandbox, int(current), s["n"], s["time"], s["e"], s["total_s"], s["counts"], s["by"], s["run"])
                       for s in done]
            if not current:
                continue
            result = json.loads((base / "result.json").read_text()) if (base / "result.json").exists() else {}
            session = (events_of(base, "session") or [{}])[-1]
            baseline = next((s["e"] for s in done if s["by"] == "baseline"), "")
            results.append((r.name, sandbox, r.agent, r.case, r.video, r.repeat, baseline, result.get("submission") or "",
                            result.get("by") or "", "" if result.get("e") is None else result["e"], len(done), sum(s["counts"] != "yes" for s in done),
                            sum(s["by"] == "agent" for s in done), int(bool(session.get("stopped_at_limit"))),
                            about.get("compactions", ""), about.get("requests", ""), about.get("long_prompts", ""),
                            about.get("usage_complete", "")))
            wait_for_gpu(config["evaluation"]["gpu_free_gb"])
            ran = subprocess.run([sys.executable, __file__, "_derive", name, sandbox], cwd=ROOT,
                                 env={**os.environ, "PHYSCODER_HARNESS": str(base / "repo")})
            failures += ran.returncode != 0
    write_table(root / "usage.tsv", ("sandbox", "session", "model", "token_type", "tokens"), usage)
    write_table(root / "time.tsv", ("sandbox", "step", "seconds"), times)
    write_table(root / "submissions.tsv", ("replicate", "sandbox", "current", "submission", "time", "e", "total_s", "counts", "by", "run"),
                listed)
    write_table(root / "results.tsv", ("replicate", "sandbox", "agent", "case", "video", "repeat", "baseline_e", "submission", "by",
                                       "e", "submissions", "over_budget", "by_agent", "stopped_at_limit", "compactions", "requests",
                                       "long_prompts", "usage_complete"), results)
    rows = [row for p in sorted((root / "derived").glob("*/submissions.tsv")) for row in read_table(p)]
    write_table(root / "metrics.tsv", ("sandbox", "submission", "by", "metric", "window", "value"),
                [(m["sandbox"], m["submission"], m["by"], m["metric"], m["window"], m["value"]) for m in rows])
    summary(root)
    if failures:
        raise SystemExit(f"{failures} sandboxes have metrics missing: their lines above say why")


def summary(root: Path) -> None:
    """The reported submissions' means per agent, and the baselines'. A replicate with no submission that counts is a method failure:
    0 for E and IoU, left out of the RMSE means, which have no natural zero, with the failure rate beside them."""
    results = read_table(root / "results.tsv")
    metric_rows = read_table(root / "metrics.tsv")
    usage = read_table(root / "usage.tsv")
    table = configs.prices()
    value = {(m["sandbox"], m["submission"], m["metric"], m["window"]): float(m["value"]) for m in metric_rows}
    print(f"{'agent':24s} {'n':>3s} {'failed':>6s} {'base E':>7s} {'E':>6s} {'IoU':>6s} {'pos m':>7s} {'USD':>8s}")
    for agent in sorted({r["agent"] for r in results}):
        rows = [r for r in results if r["agent"] == agent]
        es, bases, ious, positions, failed, cost = [], [], [], [], 0, 0.0
        for r in rows:
            cost += sum(configs.cost({field(u["token_type"]): int(u["tokens"] or 0)}, u["model"], table) or 0.0
                        for u in usage if u["sandbox"] == r["sandbox"])
            bases.append(float(r["baseline_e"]) if r["baseline_e"] else 0.0)
            if not r["submission"]:
                failed += 1
                es.append(0.0)
                ious.append(0.0)
                continue
            es.append(float(r["e"]))
            key = (r["sandbox"], r["submission"])
            if (*key, "mask_iou", "seen") in value:
                ious.append(value[(*key, "mask_iou", "seen")])
            if (*key, "position_rmse_m", "seen") in value:
                positions.append(value[(*key, "position_rmse_m", "seen")])
        mean = lambda v: f"{sum(v) / len(v):.3f}" if v else "-"
        print(f"{agent:24s} {len(rows):3d} {failed:6d} {mean(bases):>7s} {mean(es):>6s} {mean(ious):>6s} {mean(positions):>7s} {cost:8.3f}")


def field(token_type: str) -> str:
    return next(k for k, v in configs.TOKEN_TYPES.items() if v == token_type)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run").add_argument("config", type=Path)
    sub.add_parser("status").add_argument("name")
    sub.add_parser("derive").add_argument("name")
    sub.add_parser("_runner").add_argument("name")
    inner_derive = sub.add_parser("_derive")
    inner_derive.add_argument("name")
    inner_derive.add_argument("sandbox")
    inner = sub.add_parser("_replicate")
    inner.add_argument("name")
    inner.add_argument("replicate")
    inner.add_argument("sandbox")
    a = p.parse_args()
    if a.cmd == "run":
        start(a.config)
    elif a.cmd == "status":
        show_status(a.name)
    elif a.cmd == "derive":
        derive(a.name)
    elif a.cmd == "_runner":
        runner(a.name)
    elif a.cmd == "_derive":
        sys.exit(derive_sandbox(a.name, a.sandbox))
    else:
        sys.exit(run_replicate(a.name, a.replicate, a.sandbox))


if __name__ == "__main__":
    main()
