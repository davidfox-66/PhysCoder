"""A stand-in for the agent, for tests and dry runs: no model, a fixed script of what an agent does. A run that fails is the
method failing, not infrastructure, so it isn't a Session.error: the session ends, and finish takes its best submission."""
from __future__ import annotations

import subprocess
import time
import uuid
from pathlib import Path

from .base import PYTHON, TIMEOUT, Session, run_limited


class Scripted:
    """Each session appends a comment naming it to reconstruct.py (a change no step's key sees, so every call is reused)
    and runs it to its submission: a session's shape, at no cost."""
    name = "scripted"

    def __init__(self, python: tuple[str, ...] = PYTHON):
        self.python = python

    def describe(self) -> dict:
        return {"backend": self.name}

    def prepare(self, repo: Path) -> None:
        pass

    def run(self, repo: Path, prompt: str, log: Path, resume: str | None = None,
            timeout: float | None = None) -> Session:
        session, start = uuid.uuid4().hex[:8], time.time()
        recipe = repo / "reconstruct.py"
        recipe.write_text(recipe.read_text() + f"# edited in scripted session {session}\n")
        with open(repo / "run.log", "w") as out:
            code, timed_out = run_limited([*self.python, "reconstruct.py"], timeout, cwd=repo, stdout=out,
                                          stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        with open(log, "a") as out:
            out.write((repo / "run.log").read_text())
        return Session(session, code, time.time() - start, error=TIMEOUT if timed_out else None)
