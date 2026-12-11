"""Steps: the method's functions whose calls are recorded and reused.

    from physcoder.record import folder, step

    @step
    def track(Z, body, scale, anchor, camera, seed=0):
        ...
        image = folder() / "obs12.png"     # this call's folder, for anything else it saves
        return poses                       # its output

A call of a step during a run is recorded and kept:
- **Recorded.** It appends one line to `<run_dir>/calls.jsonl`: a sequence number, the step's name (`module.function`,
  e.g. "pose.track"), where it was called from (file:line), its arguments (arrays summarised by shape, dtype and a content
  hash), whether it was reused, and its seconds. Its output (what it returned) is saved beside it, in
  `calls/<seq>_<name>.pkl`: `load_output` returns it whole. A call that raises is logged with its error.
- **Reused.** A call whose key (physcoder.store: the step's code and its arguments) is stored returns the stored result
  without running, with the folder's files it made when it ran, so its record reads the same. A reused call counts the
  seconds it took when it ran (`reused`), so a run's total time is a from-scratch time. A call isn't kept when its
  result can't be pickled, or when it changed its arguments in place. What a key can't see (a file the code reads,
  unseeded randomness) isn't caught: keep such code out of steps. To draw a stochastic call again, change its seed.

A step called inside another step runs as plain code: only the outer call is kept.

Diagnostics: `note(key, value)` in a step records a diagnostic of its call. The log line shows the call's diagnostics
summarised so it stays short (a long numeric list shows its length, first and last values, minimum and maximum); they
are saved whole in `calls/<seq>_<name>.npz`, and `load_call` returns them. A reused call shows the ones it made when it
ran, and a step inside another step notes into the outer call's. Outside a run, notes are printed.

A run is active when the main script is `reconstruct.py`, when `PHYSCODER_RUN_DIR` is set, or after `set_run_dir()`
(tests). Outside a run, steps run normally, record nothing and reuse nothing. PHYSCODER_NO_STORE=1 records but reuses
nothing.

The run directory is `PHYSCODER_RUN_DIR` if set, else the next number under `runs/` (`runs/001/`, `runs/002/`, ...);
`set_run_dir` overrides both. The method's files (`reconstruct.py`, `algorithm/`) are copied into its `code/` when it
is made, so every run keeps the code it ran.
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import inspect
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import config
from .store import HARNESS, Store, digest, source_of

_RUN_DIR: list[Path | None] = [None]
_SEQ = [0]
_CALLS: list[dict] = []
"""The step call in progress (at most one: a step inside a step runs as plain code): {"seq", "name", "notes",
"folder"}."""


class _Reuse:
    """This run's store, and what its reused calls saved: how many, and the seconds they took when they ran."""
    store = None
    hits = 0
    saved = 0.0
    off: str | None = None


def git_version(repo: Path = config.REPO_ROOT) -> dict:
    """HEAD commit of the repo and whether its tracked files are modified."""
    def run(*a):
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True).stdout.strip()
    head = run("rev-parse", "HEAD") or None
    dirty = bool(run("status", "--porcelain", "--untracked-files=no", "--", ".")) if head else None   # this tree only
    return {"commit": head, "dirty": dirty}


@functools.lru_cache(maxsize=1)
def _git_cached() -> dict:
    return git_version()


@functools.lru_cache(maxsize=None)
def _file_hash(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def code_version(fn: Callable) -> dict:
    """Repo HEAD (and dirty flag) plus the hash of the file defining `fn`."""
    path = inspect.getsourcefile(fn)
    return {**_git_cached(), "file": os.path.relpath(path, config.REPO_ROOT),
            "file_sha256": _file_hash(path)}


def set_run_dir(path: Path | str | None) -> None:
    _RUN_DIR[0] = Path(path) if path is not None else None
    _SEQ[0] = 0                                       # a new run numbers its calls from 1


CODE = ("reconstruct.py", "algorithm")
"""The method's files, copied into each run's `code/` folder when the run starts."""


def snapshot(path: Path) -> None:
    """Copy the method's files (CODE) into `<path>/code/`, once: the code the run is running, kept with its record."""
    import shutil
    target = Path(path) / "code"
    if target.exists():
        return
    target.mkdir(parents=True)
    for name in CODE:
        source = config.REPO_ROOT / name
        if source.is_dir():
            shutil.copytree(source, target / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        elif source.exists():
            shutil.copy2(source, target / name)


def run_dir() -> Path:
    """This run's folder: set_run_dir's, else PHYSCODER_RUN_DIR, else the next number under RUNS_ROOT (`runs/001/`,
    `runs/002/`, ...), claimed when first asked for. The method's code is copied into its `code/` then."""
    if _RUN_DIR[0] is not None:
        return _RUN_DIR[0]
    env = os.environ.get("PHYSCODER_RUN_DIR")
    if env:
        path = Path(env)
        path.mkdir(parents=True, exist_ok=True)
    else:
        root = config.RUNS_ROOT
        root.mkdir(parents=True, exist_ok=True)
        n = max([int(p.name) for p in root.iterdir() if p.name.isdigit()], default=0) + 1
        while True:
            path = root / f"{n:03d}"
            try:
                path.mkdir()                  # claim it now, not at the first write; a race takes the next number
                break
            except FileExistsError:
                n += 1
    snapshot(path)
    _RUN_DIR[0] = path
    return path


LONG = 16
"""Numeric lists and arrays longer than this are summarised in the log line (and kept whole in `calls/`)."""


def _numeric_list(value, allow_none: bool = False) -> bool:
    """A non-empty list of numbers (and, with allow_none, Nones for missing values, but not only Nones)."""
    if not isinstance(value, (list, tuple)) or not value:
        return False
    numbers = [v for v in value if v is not None]
    return (bool(numbers) and (allow_none or len(numbers) == len(value))
            and all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) for v in numbers))


def summarise(value: Any, depth: int = 0, stats: bool = True) -> Any:
    """A short JSON-able description of a value, for the log line.

    Arrays and numeric lists longer than LONG become their shape (or length) and, with `stats`, their ends,
    minimum and maximum; arrays also get a content hash. Arguments are summarised without stats.
    """
    if isinstance(value, np.ndarray):
        out = {"__array__": list(value.shape), "dtype": str(value.dtype)}
        if value.size <= (LONG if stats else 3):          # arguments: only tiny arrays inline (e.g. a scale)
            out["values"] = value.tolist()
        else:
            out["sha256"] = hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()[:16]
            if stats and value.dtype.kind in "iuf" and np.isfinite(value).any():
                out["min"], out["max"] = float(np.nanmin(value)), float(np.nanmax(value))
        return out
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    if depth > 4:
        return f"<{type(value).__name__}>"
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {"__type__": type(value).__name__,
                **{f.name: summarise(getattr(value, f.name), depth + 1, stats) for f in dataclasses.fields(value)}}
    if isinstance(value, dict):
        return {str(k): summarise(v, depth + 1, stats) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        if _numeric_list(value, allow_none=True) and len(value) > LONG:
            out = {"__list__": len(value)}
            numbers = [float(x) for x in value if x is not None]
            if len(numbers) < len(value):
                out["none"] = len(value) - len(numbers)
            if stats:
                ends = lambda xs: [None if x is None else float(x) for x in xs]
                out.update(first=ends(value[:5]), last=ends(value[-5:]), min=min(numbers), max=max(numbers))
            return out
        if len(value) > 64:
            return {"__list__": len(value), "head": [summarise(v, depth + 1, stats) for v in value[:8]]}
        return [summarise(v, depth + 1, stats) for v in value]
    return f"<{type(value).__name__}>"


def _save_full(d, path: Path) -> None:
    """Every value in `d`, whole: numeric arrays and long numeric lists as arrays, the rest as JSON."""
    arrays: dict[str, np.ndarray] = {}

    def split(value):
        if isinstance(value, np.ndarray) and value.dtype.kind in "biuf":
            key = f"a{len(arrays)}"
            arrays[key] = value
            return {"__npz__": key}
        if _numeric_list(value) and len(value) > LONG:
            key = f"a{len(arrays)}"
            arrays[key] = np.asarray(value)
            return {"__npz__": key}
        if isinstance(value, dict):
            return {str(k): split(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [split(v) for v in value]
        if isinstance(value, (np.integer, np.floating, np.bool_)):
            return value.item()
        return value

    tree = json.dumps(split(d), default=str)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, __json__=np.array(tree), **arrays)


def _pick(run_dir: Path, which, args: dict, done: str) -> dict:
    """The last call of a run that matches: `which` a sequence number, or a step's name ("pose.track") or its module's
    ("pose"), with `args` arguments it was called with (e.g. body="ball"); among calls that have `done`."""
    rows = [json.loads(line) for line in (run_dir / "calls.jsonl").read_text().splitlines()]
    named = lambda r: r["name"] == which or r["name"].split(".")[0] == which
    pick = [r for r in rows if (r["seq"] == which if isinstance(which, int) else named(r) and done in r)
            and all(r["args"].get(k) == v for k, v in args.items())]
    if not pick:
        calls = sorted({r["name"] for r in rows})
        raise KeyError(f"no call {which!r} {args or ''} in {run_dir / 'calls.jsonl'}; steps called: {calls}")
    return pick[-1]


def load_call(run_dir, which, **args) -> dict:
    """The full diagnostics `d` of one call of a step in a run.

    Args:
        run_dir: the run directory (e.g. "runs/007").
        which: a step's name ("pose.track"), or its module's ("pose"), for its last completed call in the run; or a
            sequence number.
        args: arguments the call was made with, to pick one call of several (e.g. body="ball").
    Returns:
        `d` as the step noted it, with numeric arrays and long numeric lists as numpy arrays.
    """
    run_dir = Path(run_dir)
    row = _pick(run_dir, which, args, "full")
    if "full" not in row:
        raise KeyError(f"call {row['seq']} ({row['name']}) has no saved diagnostics (it raised: {row.get('error')})")
    with np.load(run_dir / row["full"]) as z:
        arrays = {k: z[k] for k in z.files}

    def join(value):
        if isinstance(value, dict):
            if set(value) == {"__npz__"}:
                return arrays[value["__npz__"]]
            return {k: join(v) for k, v in value.items()}
        if isinstance(value, list):
            return [join(v) for v in value]
        return value

    return join(json.loads(str(arrays.pop("__json__"))))


def active() -> bool:
    """Whether calls are recorded: a run directory was set, `PHYSCODER_RUN_DIR` is set, or the main script is reconstruct.py."""
    if _RUN_DIR[0] is not None or os.environ.get("PHYSCODER_RUN_DIR"):
        return True
    main = getattr(sys.modules.get("__main__"), "__file__", None) or ""
    return os.path.basename(main) == "reconstruct.py"


def append(entry: dict) -> None:
    d = run_dir()
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "calls.jsonl", "a") as handle:
        handle.write(json.dumps(entry, default=str) + "\n")


def note(key: str, value) -> None:
    """Record a diagnostic of the step running now (any value; arrays and long lists are kept whole in `calls/`). It is
    kept with the step's result, so a reused call shows it too. Outside a step, or outside a run, it is printed."""
    if _CALLS:
        _CALLS[-1]["notes"][key] = value
    else:
        print(f"note: {key} = {value}", flush=True)


def folder() -> Path:
    """The folder of the step running now, `<run_dir>/calls/<seq>_<name>/`, for anything else it saves (images, arrays,
    tables); its files are kept with the step's result, and a reused call puts them back. Outside a run, a new folder
    under scratch/."""
    if _CALLS:
        call = _CALLS[-1]
        if call["folder"] is None:
            call["folder"] = run_dir() / "calls" / f"{call['seq']:04d}_{call['name']}"
            call["folder"].mkdir(parents=True, exist_ok=True)
        return call["folder"]
    config.SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="folder_", dir=config.SCRATCH_ROOT))


def load_output(run_dir, which, **args):
    """What one call of a step in a run returned. `which`: a step's name ("pose.track"), or its module's ("pose"), for
    its last completed call in the run, or a sequence number; `args`: arguments the call was made with, to pick one call
    of several (e.g. body="ball"). Some outputs can't be kept (a live object): the call's line in calls.jsonl then says
    why."""
    run_dir = Path(run_dir)
    row = _pick(run_dir, which, args, "output")
    return pickle.loads((run_dir / row["output"]).read_bytes())


def _store():
    """This run's store: config.STORE_ROOT while a run is active, unless PHYSCODER_NO_STORE=1 (or `keeping` set one)."""
    if _Reuse.store is None and _Reuse.off is None:
        if os.environ.get("PHYSCODER_NO_STORE") == "1":
            _Reuse.off = "PHYSCODER_NO_STORE=1"
        else:
            _Reuse.store = Store(config.STORE_ROOT)
    return _Reuse.store


@contextmanager
def keeping(store: Store):
    """Keep and reuse the step calls made meanwhile in `store` (tests)."""
    saved = (_Reuse.store, _Reuse.hits, _Reuse.saved, _Reuse.off)
    _Reuse.store, _Reuse.hits, _Reuse.saved, _Reuse.off = store, 0, 0.0, None
    try:
        yield _Reuse
    finally:
        _Reuse.store, _Reuse.hits, _Reuse.saved, _Reuse.off = saved


def reused() -> dict:
    """{"calls": how many step calls returned a stored result, "seconds": the seconds those took when they ran, "off":
    why nothing was reused, if so}."""
    return {"calls": _Reuse.hits, "seconds": _Reuse.saved, "off": _Reuse.off}


def _files(path: Path | None) -> dict[str, bytes]:
    return {} if path is None else {p.relative_to(path).as_posix(): p.read_bytes() for p in sorted(path.rglob("*"))
                                    if p.is_file()}


def step(fn: Callable) -> Callable:
    """Decorator: a step of the method, whose calls are recorded and reused (module docstring)."""
    name = f"{fn.__module__.split('.')[-1]}.{fn.__name__}"
    signature = inspect.signature(fn)
    code = None

    @functools.wraps(fn)
    def call(*args, **kwargs):
        nonlocal code
        if _CALLS or not active():                    # inside another step, or outside a run: plain code
            return fn(*args, **kwargs)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = dict(bound.arguments)
        store, key = _store(), None
        if store is not None:
            code = code or source_of(fn)
            try:
                key = digest(HARNESS, code, arguments)
            except Exception:                         # an argument that can't be hashed: run it, keep nothing
                key = None
        caller = sys._getframe(1)
        _SEQ[0] += 1
        seq = _SEQ[0]
        entry = {"seq": seq, "name": name, "called_from": f"{_relative(caller.f_code.co_filename)}:{caller.f_lineno}",
                 "args": summarise({k: v for k, v in arguments.items() if k != "Z"}, stats=False),
                 "code": code_version(fn), "pid": os.getpid(), "started": time.time()}
        call = {"seq": seq, "name": name, "notes": {}, "folder": None}
        t0 = time.perf_counter()
        hit = store.get(key) if key else None
        if hit is not None:
            _Reuse.hits += 1
            _Reuse.saved += hit["seconds"]
            result, call["notes"], seconds = hit["result"], hit["notes"], hit["seconds"]
            if hit["files"]:
                _CALLS.append(call)
                try:
                    for rel, data in hit["files"].items():
                        (folder() / rel).parent.mkdir(parents=True, exist_ok=True)
                        (folder() / rel).write_bytes(data)
                finally:
                    _CALLS.remove(call)
        else:
            _CALLS.append(call)
            try:
                result = fn(*args, **kwargs)
            except BaseException as exc:
                entry.update(wall_s=time.perf_counter() - t0, ok=False, reused=False, d=summarise(call["notes"]),
                             error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc(limit=8))
                append(entry)
                raise
            finally:
                _CALLS.remove(call)
            seconds = time.perf_counter() - t0
            if key and digest(HARNESS, code, arguments) == key:     # unchanged arguments only
                store.put(key, {"result": result, "notes": call["notes"], "seconds": seconds,
                                "files": _files(call["folder"])})
        d = call["notes"]
        full = f"calls/{seq:04d}_{name}.npz"
        _save_full(d, run_dir() / full)
        entry.update(wall_s=time.perf_counter() - t0, seconds=seconds, ok=True, reused=hit is not None,
                     d=summarise(d), full=full)
        try:
            data = pickle.dumps(result, protocol=5)
            output = f"calls/{seq:04d}_{name}.pkl"
            (run_dir() / output).write_bytes(data)
            entry["output"] = output
        except Exception as exc:          # a live object: the call is still recorded
            entry["output_error"] = f"{type(exc).__name__}: {exc}"
        append(entry)
        return result
    return call


def _relative(path: str) -> str:
    try:
        return os.path.relpath(path, config.REPO_ROOT)
    except ValueError:
        return path
