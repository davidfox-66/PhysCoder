"""Agent backends for a session (tools/session.py). Each runs one agent session in a sandbox's repository, to the
session's end, and reports what it used.

    agent.prepare(repo)                                   # once per sandbox
    session = agent.run(repo, prompt, log, resume=None)   # one session; `resume` continues an earlier one
"""
from .base import PYTHON, Agent, Session, Usage, python_command
from .claude_code import ClaudeCode, read_log
from .scripted import Scripted

BACKENDS = {"claude-code": ClaudeCode, "scripted": Scripted}
LOG_READERS = {"claude-code": read_log}
"""How each backend's session logs are read: a new harness needs a class implementing Agent, and one of these."""

__all__ = ["BACKENDS", "LOG_READERS", "PYTHON", "Agent", "ClaudeCode", "Scripted", "Session", "Usage", "python_command"]
