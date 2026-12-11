"""An evaluation's config (configs/evals/<name>.toml, read by data/eval.py): agents crossed with a built list's videos and
repeats, each replicate one session (tools/session.py). An unknown key is refused, so a typo can't quietly leave a
setting out. Every replicate is the same single session.
"""
from __future__ import annotations

import dataclasses
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def checked(cls, raw: dict, where):
    """`raw` as a `cls`: unknown keys refused, lists as tuples so the config stays frozen."""
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise SystemExit(f"{where}: unknown keys {unknown}; known: {sorted(known)}")
    return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})


def read_toml(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"no config {path}")
    return tomllib.loads(path.read_text())


@dataclass(frozen=True)
class AgentSpec:
    """One agent an evaluation runs: a backend, a model, and, for a bigger model on fewer videos, its own `videos`."""
    harness: str
    model: str | None = None
    effort: str | None = None
    backend: str | None = None                           # who serves the model, if not the subscription
    videos: tuple | None = None

    def __post_init__(self):
        if self.harness not in ("claude-code", "scripted"):
            raise SystemExit(f"harness must be claude-code or scripted, not {self.harness!r}")
        if self.harness != "scripted" and not self.model:
            raise SystemExit(f"an agent on {self.harness} needs a model")

    @property
    def label(self) -> str:
        return "-".join(x for x in (self.model or self.harness, self.effort) if x)


@dataclass(frozen=True)
class Evaluation:
    """Agents x videos x repeats. Each is a replicate, one sandbox and one session."""
    name: str
    set: str                                             # a built list: $PHYSCODER_DATA/built/<set>/{cache,gt}/video_<n>/
    agents: tuple
    videos: str | tuple = "all"                          # "all", or case names: list positions change when a case is replaced
    repeats: int = 1
    baseline: bool = True                                # reconstruct.py as given, run and submitted before the session
    budget_s: float = 1500                               # a submission counts only within this from-scratch time
    kill_s: float = 1800                                 # the run command's timeout, which the agent is told
    session_timeout_s: float = 3600                      # the session's wall clock, shown to the agent
    harness_ref: str = "HEAD"                            # resolved to one commit at the start; a dirty harness is refused
    workers: int = 1                                     # sandboxes at once: one GPU, and the budget is wall clock
    max_usd: float | None = None                         # stop starting replicates past this; never kills one in progress
    retries: int = 2                                     # new sandboxes for a replicate that failed as infrastructure
    retry_wait_s: float = 300
    gpu_free_gb: float = 8                               # refuse to start, and hold a replicate, with less than this free


def evaluation(path: Path) -> Evaluation:
    """An evaluation's config, checked: agents differ by label."""
    path = Path(path)
    raw = read_toml(path)
    agents = tuple(checked(AgentSpec, a, f"{path}, an agent") for a in raw.pop("agents", ()))
    ev = checked(Evaluation, {**raw, "agents": agents}, path)
    if not agents:
        raise SystemExit(f"{path}: no agents")
    labels = [a.label for a in agents]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"{path}: agents must differ by model and effort, but have {labels}")
    return ev


TOKEN_TYPES = {"input_tokens": "input", "cache_read_tokens": "cache_read", "cache_write_5m_tokens": "cache_write_5m",
               "cache_write_1h_tokens": "cache_write_1h", "output_tokens": "output"}
"""A Usage's fields, and their names in configs/prices.toml."""


def prices() -> dict:
    return read_toml(CONFIGS / "prices.toml")["models"]


def cost(usage: dict, model: str, table: dict | None = None) -> float | None:
    """USD for one model's tokens ({a Usage's field: tokens}), or None if the table has no price for the model."""
    rates = (prices() if table is None else table).get(model)
    if rates is None:
        return None
    return sum(usage.get(field_, 0) * rates[kind] for field_, kind in TOKEN_TYPES.items()) / 1e6
