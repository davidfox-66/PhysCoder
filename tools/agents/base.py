"""What every backend provides, and what a session reports."""
from __future__ import annotations

import os
import signal
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

PYTHON = tuple(os.environ.get("PHYSCODER_PYTHON", "conda run --no-capture-output -n physcoder python").split())
"""How a sandbox's Python is run: the environment its harness and the agent's commands use."""


def python_command(env: str | None) -> tuple[str, ...]:
    """How Python is run in a setup's environment (a conda name, or a path to one); by default, PYTHON."""
    if env is None:
        return PYTHON
    return ("conda", "run", "--no-capture-output", "-p" if "/" in env else "-n", env, "python")


TIMEOUT = "timeout"
"""Session.error for a session its time limit stopped."""


@dataclass
class Usage:
    """Tokens, as a backend reports them, with cache reads and writes kept apart and writes split by lifetime. A price comes
    from these, per model id (`configs/prices.toml`), never from a backend's own cost figure."""
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_5m_tokens: int = 0
    cache_write_1h_tokens: int = 0
    output_tokens: int = 0


@dataclass
class Session:
    """One process of an agent. `models` holds what the backend reported for this process, per model id. Killed before its result row,
    that's what its log's requests add up to, or None if it can't say (its output tokens are unknown, not 0). `error` is why the session
    failed as infrastructure (a timeout, a rate limit, a login, the API): such a session isn't a trial, and is never scored."""
    id: str | None
    exit_code: int
    seconds: float
    models: dict[str, Usage] | None = field(default_factory=dict)
    api_seconds: float | None = None
    error: str | None = None


@dataclass
class ToolCall:
    """One tool call, from when the model asked for it to when its result came back. `method` marks a run of the method
    (a Bash call that runs reconstruct.py), which counts whole as optimisation time."""
    name: str
    method: bool
    start: float
    end: float | None


@dataclass
class SessionLog:
    """What one process's log says, as a backend's parser reads it. `totals` and `api_seconds_total` are the conversation's running
    totals at its result row, and None without one: the session was killed. `requests` sums its API requests per model; input
    and cache counts are right, and output counts only if `output_known`."""
    id: str | None = None
    totals: dict[str, Usage] | None = None
    api_seconds_total: float | None = None
    process_seconds: float | None = None
    requests: dict[str, Usage] = field(default_factory=dict)
    output_known: bool = False
    tools: list[ToolCall] = field(default_factory=list)
    n_requests: int = 0
    n_long_prompts: int = 0                                # prompts of over LONG_PROMPT tokens, which some models price higher
    compactions: int = 0


LONG_PROMPT = 100_000


def difference(totals: dict[str, Usage], before: dict[str, Usage]) -> dict[str, Usage]:
    """What was added to running totals since `before`: one process's usage, per model."""
    zero = Usage()
    return {model: Usage(*(getattr(u, f) - getattr(before.get(model, zero), f) for f in vars(zero)))
            for model, u in totals.items()}


def union_seconds(spans: list[tuple[float, float]]) -> float:
    """The time covered by possibly overlapping spans."""
    total, reach = 0.0, None
    for start, end in sorted(spans):
        if reach is None or start > reach:
            total += end - start
            reach = end
        elif end > reach:
            total += end - reach
            reach = end
    return total


class Agent(Protocol):
    name: str

    def describe(self) -> dict:
        """The agent as the manifest records it."""

    def prepare(self, repo: Path) -> None:
        """Ready a sandbox's repository for this agent, once, before its first session."""

    def run(self, repo: Path, prompt: str, log: Path, resume: str | None = None,
            timeout: float | None = None) -> Session:
        """One session in `repo`, to its end or its time limit, with its log appended to `log`."""


def run_limited(cmd: list[str], timeout: float | None, **kwargs) -> tuple[int, bool]:
    """Run `cmd` in a process group of its own: (exit code, whether `timeout` seconds stopped it). The whole group is stopped,
    so a run the session started doesn't outlive it."""
    process = subprocess.Popen(cmd, start_new_session=True, **kwargs)
    try:
        return process.wait(timeout), False
    except subprocess.TimeoutExpired:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(process.pid, sig)
                process.wait(10)
            except (subprocess.TimeoutExpired, ProcessLookupError):
                pass
        return process.wait(), True
