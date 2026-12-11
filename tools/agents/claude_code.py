"""Claude Code as the agent: `claude -p` in the sandbox's repository. By default each
session runs in a bubblewrap jail (jail.py) that shows it only the sandbox, its video's Z, the conda environment and Claude Code itself, so its own
permission checks are opened (bypassPermissions) and only the sandbox's deny rules remain. Without the jail
(`jailed=False`), the sandbox's allow rules are what bind it (dontAsk)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

from .base import LONG_PROMPT, TIMEOUT, Session, SessionLog, ToolCall, Usage, difference, run_limited
from .jail import HOME, available, fixed_mounts, hidden, jail

FLAGS = ["--settings", ".claude/settings.json", "--strict-mcp-config", "--output-format", "stream-json", "--verbose",
         "--include-partial-messages"]
"""Every session's flags besides the prompt, model, effort and tools. The rules are passed with --settings because a
folder nobody has trusted has its project allow rules ignored. Output tokens are right only in the result row and in the partial
messages' message_delta rows, so with those a killed session's output can still be counted."""
ROUTES = {"anthropic": (None, "ANTHROPIC_API_KEY")}
"""Who else can serve Claude Code, through an Anthropic-style route: its address, and the name of its key in KEYS. With no address
it's Anthropic's API, paid by the key rather than the subscription."""
LOCAL = "vllm"
"""A server of our own: vLLM's Anthropic route (`vllm serve`), at $PHYSCODER_VLLM_URL with the key $PHYSCODER_VLLM_KEY (the
session's process gets neither variable, only Claude Code's own). It serves one model by the name the config gives, and Claude Code's
model tiers all go to it, since a side request for a Claude model would fail there."""
KEYS = (Path(__file__).resolve().parents[2] / ".env",)
"""Where keys are kept, searched in order. Not in git."""
TOOLS = "Bash,Read,Edit,Write"
"""The built-in tools the agent gets. Every other tool, and slash commands, are left out of its context."""


def tool_flags(tools: str) -> list[str]:
    """The flags that give the agent only `tools` (comma-separated built-in names), with slash commands off."""
    return ["--tools", tools, "--disable-slash-commands"]


def find_claude(explicit: str | None = None) -> str:
    """The Claude Code binary: `explicit`, $CLAUDE_BIN, `claude` on PATH, or the newest VS Code extension's."""
    for candidate in (explicit, os.environ.get("CLAUDE_BIN"), shutil.which("claude")):
        if candidate and Path(candidate).exists():
            return str(candidate)
    extensions = Path.home() / ".vscode-server/extensions"
    bundled = sorted(extensions.glob("anthropic.claude-code-*/resources/native-binary/claude"))
    if bundled:
        return str(bundled[-1])
    raise SystemExit("no Claude Code binary found; pass one or set CLAUDE_BIN")


def route_env(backend: str | None, keys: Path | tuple = KEYS, model: str | None = None) -> dict:
    """The variables that send a session to another server. The key is read where it's kept, and never written down here."""
    if backend is None:
        return {}
    if backend == LOCAL:
        url, key = os.environ.get("PHYSCODER_VLLM_URL"), os.environ.get("PHYSCODER_VLLM_KEY")
        if not url or not key:
            raise SystemExit("backend vllm needs PHYSCODER_VLLM_URL and PHYSCODER_VLLM_KEY (the running server's address and key)")
        tiers = {f"ANTHROPIC_DEFAULT_{tier}_MODEL": model for tier in ("OPUS", "SONNET", "HAIKU")} if model else {}
        return {"ANTHROPIC_BASE_URL": url, "ANTHROPIC_AUTH_TOKEN": key, **tiers}
    if backend not in ROUTES:
        raise SystemExit(f"no route to backend {backend!r}: {sorted(ROUTES)}")
    url, name = ROUTES[backend]
    files = (keys,) if isinstance(keys, Path) else keys
    for path in files:
        for line in path.read_text().splitlines() if path.exists() else []:
            key, _, value = line.partition("=")
            if key.strip() == name and value.strip():
                value = value.strip().strip("'\"")
                return {"ANTHROPIC_API_KEY": value} if url is None else {"ANTHROPIC_BASE_URL": url, "ANTHROPIC_AUTH_TOKEN": value}
    raise SystemExit(f"backend {backend} needs {name} in one of {[str(p) for p in files]}")


def conda_paths() -> list[Path]:
    """The conda install's folder, for the jail to show: where it really is, and also the path conda knows it by, if that goes
    through a symlink, since its scripts and environments name that path."""
    exe = Path(os.environ.get("CONDA_EXE", HOME / "miniconda3/bin/conda")).absolute()
    return list(dict.fromkeys([exe.resolve().parents[1], exe.parents[1]]))


def clean_env() -> dict:
    """This process's environment without CLAUDE* and MCP_* (another session's settings and sockets), and without ANTHROPIC_* (a key
    or address in the shell), so that only a backend's route decides who serves a session and who pays."""
    return {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "MCP_", "ANTHROPIC_", "PHYSCODER_VLLM_"))}


def last_session(log: Path) -> tuple[str | None, dict]:
    """The id of the log's last session, and its result event ({} if it has none)."""
    session, result = None, {}
    for line in log.read_text().splitlines() if log.exists() else []:
        if not line.startswith("{"):
            continue
        event = json.loads(line)
        if event.get("type") == "system" and event.get("subtype") == "init":
            session, result = event.get("session_id"), {}
        elif event.get("type") == "result":
            result = event
    return session, result


def split_writes(total: int, five: int, hour: int) -> tuple[int, int]:
    """Cache writes by lifetime. A server may report writes without saying how long they last: those count as 5-minute writes, so that
    no token is lost."""
    return five + max(total - five - hour, 0), hour


def model_totals(result: dict) -> dict[str, Usage]:
    """A result row's modelUsage: per model id, the conversation's totals so far, over every process that resumed it. It also counts
    what `usage` leaves out, such as a side request of Claude Code's own, so it's the fuller bill."""
    out = {}
    for model, u in (result.get("modelUsage") or {}).items():
        five, hour = split_writes(u.get("cacheCreationInputTokens", 0), u.get("cacheCreationEphemeral5mInputTokens", 0),
                                  u.get("cacheCreationEphemeral1hInputTokens", 0))
        out[model] = Usage(u.get("inputTokens", 0), u.get("cacheReadInputTokens", 0), five, hour, u.get("outputTokens", 0))
    return out


def _seconds(stamp: str) -> float:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()


def read_log(log: Path) -> SessionLog:
    """A session's stream-json log. Claude Code writes one row per content block, each with its request's usage, so requests are
    told apart by message id. Those rows can't be trusted alone: their output counts are placeholders, and on Qwen their input is the
    whole prompt, with no cache counts. A request's true counts are in its last message_delta, on top of what they say. A request still
    in flight when a session is killed has neither, and isn't counted."""
    out = SessionLog()
    usage, final, calls = {}, {}, {}
    current = None
    for line in log.read_text().splitlines() if log.exists() else []:
        if not line.startswith("{"):
            continue
        row = json.loads(line)
        kind = row.get("type")
        if kind == "system" and row.get("subtype") == "init":
            out.id = row.get("session_id")
        elif kind == "system" and row.get("subtype") == "compact_boundary":
            out.compactions += 1
        elif kind == "stream_event":
            event = row["event"]
            if event["type"] == "message_start":
                current = event["message"]["id"]
            elif event["type"] == "message_delta" and current:
                final[current] = event["usage"]
        elif kind == "assistant":
            message = row["message"]
            if message.get("model") != "<synthetic>":
                usage[message["id"]] = (message["model"], message["usage"])
            for block in message["content"]:
                if block.get("type") == "tool_use":
                    command = str(block["input"].get("command", "")) if block["name"] == "Bash" else ""
                    calls[block["id"]] = ToolCall(block["name"], "reconstruct.py" in command, _seconds(row["timestamp"]), None)
        elif kind == "user" and "timestamp" in row:
            content = row["message"].get("content")
            for block in content if isinstance(content, list) else []:
                if block.get("type") == "tool_result" and block["tool_use_id"] in calls:
                    calls[block["tool_use_id"]].end = _seconds(row["timestamp"])
        elif kind == "result":
            out.totals = model_totals(row)
            out.api_seconds_total = row.get("duration_api_ms", 0) / 1000
            out.process_seconds = row.get("duration_ms", 0) / 1000
    out.tools = list(calls.values())
    if final:                                                     # with partial messages, one without a final count was in flight
        usage = {message_id: v for message_id, v in usage.items() if message_id in final}
    out.n_requests = len(usage)
    for message_id, (model, u) in usage.items():
        total = out.requests.setdefault(model, Usage())
        u = {**u, "output_tokens": 0, **final.get(message_id, {})}
        created = u.get("cache_creation") or {}
        five, hour = split_writes(u.get("cache_creation_input_tokens", 0), created.get("ephemeral_5m_input_tokens", 0),
                                  created.get("ephemeral_1h_input_tokens", 0))
        total.input_tokens += u.get("input_tokens", 0)
        total.cache_read_tokens += u.get("cache_read_input_tokens", 0)
        total.cache_write_5m_tokens += five
        total.cache_write_1h_tokens += hour
        total.output_tokens += u["output_tokens"]
        out.n_long_prompts += sum(u.get(k, 0) for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")) > LONG_PROMPT
    out.output_known = bool(final)
    return out


def failure(code: int, result: dict, timed_out: bool) -> str | None:
    """Why a session failed as infrastructure, from its exit and its result row; None if it ran to an end of its own."""
    if timed_out:
        return TIMEOUT
    status = result.get("api_error_status")
    text = str(result.get("result") or "").lower()
    if status == 429 or (result.get("is_error") and ("rate limit" in text or "usage limit" in text)):
        return "rate_limit"
    if status in (401, 403) or (result.get("is_error") and ("log in" in text or "login" in text)):
        return "login"
    if status:
        return f"api_{status}"
    if result.get("is_error"):
        return f"error_{result.get('subtype') or 'unknown'}"
    if not result:
        return "no_result"
    return f"exit_{code}" if code else None


class ClaudeCode:
    """One `claude -p` per session, with its stream-json log appended to the session's log. A result row mixes two scopes: `usage` and `duration_ms` cover its process,
    while `modelUsage`, `total_cost_usd` and `duration_api_ms` are running totals over every process that resumed the
    conversation. A session's usage and API time here are differences of the running totals, so they cover its process."""
    name = "claude-code"

    def __init__(self, model: str, effort: str | None, tools: str = TOOLS, binary: str | None = None,
                 jailed: bool = True, backend: str | None = None):
        if jailed and not available():
            raise SystemExit("bwrap isn't installed: install it, or run unjailed (jailed=False)")
        self.model, self.effort, self.jailed, self.backend = model, effort, jailed, backend
        self.route = route_env(backend, model=model)
        self.binary = find_claude(binary)
        mode = "bypassPermissions" if jailed else "dontAsk"
        self.flags = ["--permission-mode", mode, *FLAGS, *tool_flags(tools)]
        self.totals: dict[str, tuple[dict[str, Usage], float]] = {}     # conversation -> its running totals so far

    def describe(self) -> dict:
        out = subprocess.run([self.binary, "--version"], capture_output=True, text=True, env=clean_env(), timeout=60)
        return {"backend": self.name, "binary": self.binary, "version": out.stdout.strip() or out.stderr.strip(),
                "model": self.model, "effort": self.effort, "flags": self.flags, "jailed": self.jailed, "served_by": self.backend}

    def prepare(self, repo: Path) -> None:
        """With the jail: the sessions' home, <sandbox>/home, holding a copy of this user's Claude Code config that
        knows only this repository (trusted, so its project settings apply)."""
        if not self.jailed:
            return
        home = Path(repo).parent / "home"
        (home / ".claude").mkdir(parents=True, exist_ok=True)
        config = json.loads((HOME / ".claude.json").read_text())
        config["projects"] = {str(repo): {"hasTrustDialogAccepted": True, "hasCompletedProjectOnboarding": True}}
        (home / ".claude.json").write_text(json.dumps(config, indent=1))

    def _jailed(self, cmd: list[str], repo: Path) -> list[str]:
        """`cmd` in the jail: the sandbox writable, its harness records hidden (jail.hidden), with what isn't the agent's
        read-only (jail.fixed_mounts); its video's Z, the conda environment and Claude Code read-only; the shared CoACD
        cache writable, and this user's Claude Code credentials, unless another server's key is doing their work. The
        session's transcript stays in the jail's own memory: its log is in agent/, and no later session resumes it."""
        base = Path(repo).parent
        settings = json.loads((repo / "experiment.json").read_text())
        from physcoder import config                                    # the dev checkout's defaults, as new_sandbox's
        cache = Path(settings.get("cache_root") or config.DEFAULT_CACHE_ROOT)
        video = int(settings.get("video") or config.DEFAULT_VIDEO_ID)
        coacd = cache / "_coacd"
        coacd.mkdir(exist_ok=True)
        conda = conda_paths()
        read = [*conda, Path(self.binary).resolve().parents[2], cache / f"video_{video:05d}"]
        editable = json.loads((base / "manifest.json").read_text()).get("editable", ("reconstruct.py", "algorithm/**",
                                                                                    "scratch/**"))
        after = [*hidden(base), *fixed_mounts(repo, editable), "--tmpfs", str(HOME / ".claude")]
        credentials = [] if self.route else [HOME / ".claude/.credentials.json"]
        for path in credentials:
            after += ["--bind", str(path), str(path)]
        return jail(cmd, home=base / "home", read=read, write=[base, coacd, *credentials], after=after, cwd=repo)

    def run(self, repo: Path, prompt: str, log: Path, resume: str | None = None,
            timeout: float | None = None) -> Session:
        cmd = [self.binary, "-p", prompt, *(["--resume", resume] if resume else []),
               "--model", self.model, *(["--effort", self.effort] if self.effort else []), *self.flags]
        if self.jailed:
            cmd = self._jailed(cmd, repo)
        start = time.time()
        clock = {"PHYSCODER_CLOCK_START": f"{start:.0f}", **({"PHYSCODER_CLOCK_LIMIT": f"{timeout:.0f}"} if timeout else {})}
        with open(log, "a") as out, open(log.with_suffix(".err"), "a") as err:
            code, timed_out = run_limited(cmd, timeout, cwd=repo, stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                                          env={**clean_env(), **self.route, **clock})
        session, result = last_session(log)
        seconds = time.time() - start
        error = failure(code, result, timed_out)
        if not result:                                            # killed before its result row: what its requests' rows say, if they can
            requests = read_log(log)
            return Session(session or resume, code, seconds, requests.requests if requests.output_known else None, None, error)
        totals, api = model_totals(result), result.get("duration_api_ms", 0) / 1000
        before, api_before = self.totals.get(resume, ({}, 0.0))
        self.totals[session] = totals, api
        return Session(session, code, seconds, difference(totals, before), api - api_before, error)
