"""Video id, paths, time budget, enabled views.

Every filesystem location the fixed runtime uses resolves through here; each
can be overridden with an environment variable.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
"""The workspace's root: `workspace/` in the dev repository, the repository itself in a sandbox."""


def cores() -> int:
    """The CPU cores this process may use: on a cluster, its job's share, which os.cpu_count() (the whole node) doesn't say."""
    return len(os.sched_getaffinity(0))


def _experiment_value(key: str):
    """A value fixed by this checkout's experiment.json (an experiment's video and cache), else None."""
    try:
        return json.loads((REPO_ROOT / "experiment.json").read_text()).get(key)
    except (OSError, ValueError):
        return None


# The video: an experiment's experiment.json fixes it (`video`, `cache_root`); otherwise PHYSCODER_VIDEO_ID and
# PHYSCODER_CACHE_ROOT, else video 1.
DEFAULT_VIDEO_ID = int(_experiment_value("video") or os.environ.get("PHYSCODER_VIDEO_ID", 1))

RUNS_ROOT = Path(os.environ.get("PHYSCODER_RUNS_ROOT", REPO_ROOT / "runs"))
"""Per-run records, `runs/<NNN>/` (physcoder.record), and the submission log `runs/submissions.tsv` (physcoder.clock)."""

DATA_ROOT = Path(os.environ.get("PHYSCODER_DATA", Path.home() / "physcoder_data"))
"""Where the data lives: the built video lists (`built/<set>/{cache,gt}`), the sandboxes and the evaluations' records."""
DEFAULT_CACHE_ROOT = DATA_ROOT / "cache"
"""The cache used when neither an experiment nor PHYSCODER_CACHE_ROOT names one."""
CACHE_ROOT = Path(_experiment_value("cache_root") or os.environ.get("PHYSCODER_CACHE_ROOT", DEFAULT_CACHE_ROOT))
"""Z cache, `<CACHE_ROOT>/video_<NNNNN>/{frames,Z}`."""

SCRATCH_ROOT = Path(os.environ.get("PHYSCODER_SCRATCH_ROOT", REPO_ROOT / "scratch"))
"""Default home for throwaway output (gitignored)."""

_IN_SANDBOX = (REPO_ROOT / "experiment.json").exists()
STORE_ROOT = Path(os.environ.get("PHYSCODER_STORE_ROOT")
                  or (REPO_ROOT.parent / "store" if _IN_SANDBOX else SCRATCH_ROOT / "store"))
"""Results of step calls kept for reuse (physcoder.record, physcoder.store): beside the repository in a sandbox, where only the harness
writes them. PHYSCODER_NO_STORE=1 turns reuse off (every call runs)."""

# The simulator F, the same for every dataset: every dynamics parameter with
# its default and status. Simulator-level settings (one value per simulator) are always taken from
# here, by E and by every Scene; per-candidate parameters are the defaults of `Materials`. A
# `free` parameter may be changed by the method; a `fixed` one should stay at its default (not
# enforced; `submit` records departures). No search bounds here: those belong to the method.
_SOLIMP = [0.9, 0.95, 0.001, 0.5, 2.0]
_PER_CANDIDATE = {
    "mass": {"default": 1.0, "free": True},
    "mass_spread": {"default": [1.0, 1.0, 1.0], "free": True},
    "com_offset": {"default": [0.0, 0.0, 0.0], "free": True},
    "linear_damping": {"default": 0.0, "free": True},
    "angular_damping": {"default": 0.05, "free": True},
    "friction": {"default": [0.0542, 0.005, 0.0001], "free": True},     # sliding, torsional, rolling
    "solref": {"default": [0.05, 1.0], "free": True},                  # time constant (s), damping ratio
    "solimp": {"default": _SOLIMP, "free": True},
    "margin": {"default": 0.0, "free": True},
    "gap": {"default": 0.0, "free": True},
    "solmix": {"default": 1.0, "free": True},            # combine = "mujoco" only
    "priority": {"default": 0, "free": True},            # combine = "mujoco" only
}
SIMULATOR_LEVEL = ("step", "gravity", "cone", "condim", "combine", "impratio", "iterations", "tolerance",
                   "noslip_iterations", "multiccd", "collision_threshold", "density", "viscosity")
"""The simulator-level settings: one value per simulator, always the configured default."""
_SIMULATOR_LEVEL = {
    "gravity": {"default": [0.0, 0.0, -9.81], "free": False},
    "cone": {"default": "elliptic", "free": False},
    "condim": {"default": 3, "free": False},
    "combine": {"default": "mujoco", "free": False},       # MuJoCo's own rule: priority, then max friction, solmix-weighted solref/solimp
    "impratio": {"default": 1.0, "free": False},
    "iterations": {"default": 100, "free": False},
    "tolerance": {"default": 1e-8, "free": False},
    "noslip_iterations": {"default": 0, "free": False},
    "density": {"default": 0.0, "free": False},
    "viscosity": {"default": 0.0, "free": False},
}
SIMULATOR = {"parameters": {"step": {"default": 1 / 120, "free": True}, **_SIMULATOR_LEVEL,
                            "multiccd": {"default": True, "free": False},       # on (MuJoCo leaves it off): several contacts between flat faces
                            "collision_threshold": {"default": 0.2, "free": False}, **_PER_CANDIDATE}}
"""The one simulator every video is reconstructed with, whatever its dataset."""


def simulator_for(dataset: str | None = None, repo: Path | None = None) -> dict:
    """{name: {"default", "free"}} for every parameter of the simulator (`dataset` is accepted and ignored: every
    dataset has the same one).

    Statuses are SIMULATOR's, overridden by the experiment's `parameter_status` (`experiment(repo)`).
    """
    table = {k: dict(v) for k, v in SIMULATOR["parameters"].items()}
    for name, status in experiment(REPO_ROOT if repo is None else repo)["parameter_status"].items():
        if name not in table:
            raise ValueError(f"parameter_status names unknown parameter {name!r}; known: {sorted(table)}")
        if status not in ("free", "fixed"):
            raise ValueError(f"parameter_status[{name!r}] must be 'free' or 'fixed', got {status!r}")
        if status == "free" and name in SIMULATOR_LEVEL:
            raise ValueError(f"{name} is a simulator-level setting; those are fixed")
        table[name]["free"] = status == "free"
    return table


# The session (physcoder.session): its time limit, the method's time budget and the run command's kill time. A sandbox
# overrides any of these in `<repo>/experiment.json` (written by tools/new_sandbox.py, untracked, read-only to the agent).
EXPERIMENT = {
    "name": "default",
    "budget_s": 1500,             # a submission counts only if the run's from-scratch total_seconds is at most this
    "kill_s": 1800,               # the run command's `timeout`
    "session_timeout_s": None,    # the session's wall clock (s); the harness stops the session there. None: no limit
    "parameter_status": {},       # {parameter: "free" | "fixed"} overriding SIMULATOR's statuses
    "video": None,                # the experiment's video and its dataset's cache (None: DEFAULT_VIDEO_ID and
    "cache_root": None,           # CACHE_ROOT); read at import, above
}


def experiment(repo: Path = REPO_ROOT) -> dict:
    """The loop settings: EXPERIMENT, overridden by `<repo>/experiment.json` if present."""
    import json
    settings = {**EXPERIMENT, "parameter_status": dict(EXPERIMENT["parameter_status"])}
    path = Path(repo) / "experiment.json"
    if path.exists():
        extra = json.loads(path.read_text())
        unknown = sorted(set(extra) - set(EXPERIMENT))
        if unknown:
            raise ValueError(f"{path}: unknown settings {unknown}; known: {sorted(EXPERIMENT)}")
        settings.update(extra)
    return settings
