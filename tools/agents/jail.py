"""A bubblewrap jail for an agent session, for any harness. The session sees the system's programs and libraries, the
paths it is given (read-only or writable, at their own paths), and a home folder of its own in place of this user's;
nothing else of this machine's disk exists for it: not the dev repository, other videos, other sandboxes, or other
sessions' transcripts. The network stays on, because the agent's model is behind it. Inside, the harness's own
permission checks can be opened, so every harness gives the agent the same shell.

    command = jail(["claude", "-p", ...], home=base / "home", read=[...], write=[...], after=hidden(base), cwd=repo)
"""
from __future__ import annotations

import shutil
from pathlib import Path

HOME = Path.home()
SYSTEM = ("/usr", "/etc", "/run", "/sys")
"""Read-only: programs, libraries, configuration (DNS, certificates), and /sys for the GPU driver."""
LINKS = {"/bin": "usr/bin", "/lib": "usr/lib", "/lib64": "usr/lib64", "/sbin": "usr/sbin"}


def available() -> bool:
    return shutil.which("bwrap") is not None


def hidden(base: Path) -> list[str]:
    """bwrap arguments that hide a sandbox `base`'s harness records from the session, mounted after it: its agent logs, the
    sessions' home as a folder, what finish keeps of the session's end, and the manifest."""
    args = ["--tmpfs", str(base / "agent"), "--tmpfs", str(base / "home")]
    if (base / "session_end").exists():
        args += ["--tmpfs", str(base / "session_end")]
    return args + ["--ro-bind", "/dev/null", str(base / "manifest.json")]


def fixed_mounts(repo: Path, editable) -> list[str]:
    """bwrap arguments that make everything in a sandbox's repository read-only but what the agent may edit (`editable`: paths, or
    folders ending in /**). A harness's own permission rules bind only its own tools, and the agent has a whole shell, so this is what
    enforces them, for any harness. Git's folder, the runs and what Python or MuJoCo leave behind stay as they are."""
    open_ = {e.split("/")[0] for e in editable} | {".git", "runs", "run.log", "__pycache__", "MUJOCO_LOG.TXT"}
    return [a for p in sorted(Path(repo).iterdir()) if p.name not in open_ for a in ("--ro-bind", str(p), str(p))]


def jail(command: list[str], home: Path, read=(), write=(), cwd: Path | None = None, after=()) -> list[str]:
    """`command` run in the jail. `home` (a folder on disk) stands in for this user's home, at its path; `read` and
    `write` are paths shown at their own paths, read-only or writable, mounted after the home so they may lie inside
    it; `after` is any more bwrap arguments, mounted last, to cut those down. The devices are shared (the GPU), /proc is the
    jail's own, and /tmp is empty."""
    args = ["bwrap", "--die-with-parent", "--unshare-pid", "--unshare-ipc", "--proc", "/proc", "--dev-bind", "/dev",
            "/dev", "--tmpfs", "/tmp", "--tmpfs", "/var/tmp"]
    for p in SYSTEM:
        args += ["--ro-bind", p, p]
    for link, target in LINKS.items():
        args += ["--symlink", target, link] if Path(link).is_symlink() else ["--ro-bind", link, link]
    args += ["--bind", str(home), str(HOME)]
    for p in read:
        args += ["--ro-bind", str(p), str(p)]
    for p in write:
        args += ["--bind", str(p), str(p)]
    args += after
    if cwd is not None:
        args += ["--chdir", str(cwd)]
    return [*args, "--", *command]
