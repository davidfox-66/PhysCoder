"""Create a sandbox for one agent instance on one video.

    PYTHONPATH=$PWD python tools/new_sandbox.py <name> [--ref HEAD] [--video 1] [--session-timeout 3600] [--free NAME]
                                                [--fix NAME]

Usually made by tools/session.py, which also runs the baseline, the agent's session and its finish.

Makes `<SANDBOXES>/<name>/`:

    repo/    a new git repository holding the ref's `workspace/` (WORKSPACE) as its only commit, on branch
             exp/video<id>/<name>: no history, no other branches, no remote, and nothing from outside
             workspace/, so neither the repository's history nor its tools reach the agent; every tracked file
             except reconstruct.py and algorithm/ read-only, and physcoder/ not writable;
             repo/runs -> ../runs; .claude/settings.json with the permission rules below;
             experiment.json (read-only, untracked): the session settings from the flags (physcoder.config.EXPERIMENT),
             including `parameter_status` from --free / --fix (which simulator parameters the method may change)
    runs/    the run records of this sandbox only, one folder per run (runs/<NNN>/), and runs/submissions.tsv
    manifest.json   what this experiment is: the harness ref and commit, the video, the settings, and a log of
             every start, resume and change of settings

Permission rules (`.claude/settings.json`; deny rules apply in every mode):
- Edit/Write only reconstruct.py, algorithm/**, scratch/** and run.log. No web tools.
- No reads of: this checkout outside the sandbox, the engine under the interface (physcoder/engine/; the agent is
  told to use API.md and not to read physcoder/ at all), the store of cached results, every folder of the data root
  (DATA_ROOT) but this video's
  cache and this sandbox, other
  videos' caches, other sandboxes and run records, and every
  Claude Code session directory that exists when the sandbox is made (other
  sessions' transcripts and scratch, including the operator's).
- Allowed shell commands: the run command (`timeout ...`), git (not push), python (`conda run`,
  `python`, `python3`), and read-only inspection (cat, head, tail, grep, ls, wc, ...).
  These rules bind Claude Code's own tools; code the agent runs can open any file this user can.
- The session clock: a PostToolUse hook runs physcoder/clock.py after every tool call, so the agent sees the time used and
  left and its best submission (PHYSCODER_CLOCK_START and PHYSCODER_CLOCK_LIMIT come from the harness; without them it says nothing).

Start the agent from `repo/` with the printed command. `dontAsk` mode refuses
anything not allowed instead of prompting, so it can run unattended. The rules
are passed with `--settings` too: Claude Code ignores a new folder's project
allow rules until the folder is trusted. When launching from inside another
Claude Code session, unset its CLAUDE* and MCP_* environment variables first,
and detach it (`setsid nohup ... &`): a child of that session dies with it.
A stopped agent continues with `claude -p "<note>" --resume <session id>`
plus the same flags; the session id is in its first stream-json event.

Removing a sandbox: `chmod -R u+w <SANDBOXES>/<name> && rm -rf <SANDBOXES>/<name>`.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shlex
import stat
import subprocess
import sys
import tarfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "workspace", ROOT):              # the harness in workspace/, and the tools package
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from physcoder import config  # noqa: E402

SANDBOXES = Path(os.environ.get("PHYSCODER_SANDBOXES", config.DATA_ROOT / "sandboxes"))
DATA_ROOT = SANDBOXES.parent
"""Everything under it but this video's cache and this sandbox is read-denied (any folder that exists when the sandbox
is made)."""
WORKSPACE = "workspace"
"""The folder of the dev repository that a sandbox gets, and nothing else."""
WORKTREE = "WORKTREE"
"""A ref that stands for the working tree as it is (tracked and untracked files, not ignored ones): a sandbox from
uncommitted work, for development and tests. Its manifest records HEAD and that the tree was used."""
MANIFEST = "manifest.json"
EDITABLE = ("reconstruct.py", "algorithm/**", "scratch/**", "run.log")
"""Paths the agent may change (a trailing /** covers a directory, new files included)."""
READ_ONLY_DIRS = ("physcoder",)
PROMPT = "Read program.md and follow it: do the setup, then improve the scene until the time is up."


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def _abs(path: Path) -> str:
    """A permission-rule path: `//` marks an absolute path."""
    return "/" + str(path)


def _python_rules(env: Path | None) -> list[str]:
    """The allowed ways to run Python: any conda environment, or only `env` (a start with its own environment:
    its conda run, or its interpreter by path, under `timeout` or not)."""
    if env is None:
        return ["Bash(timeout *)", "Bash(conda run *)", "Bash(python *)", "Bash(python3 *)"]
    run = f"conda run --no-capture-output -p {env} *"
    return [f"Bash({run})", f"Bash(timeout * {run})", f"Bash({env}/bin/python *)",
            f"Bash(timeout * {env}/bin/python *)"]


def _settings(repo: Path, video_id: int, cache_root: Path) -> dict:
    home = Path.home()
    cache_video = cache_root / f"video_{video_id:05d}"
    editable = EDITABLE
    other_videos = sorted(p for p in cache_root.glob("video_*") if p != cache_video)
    other_sandboxes = sorted(p for p in SANDBOXES.iterdir() if p != repo.parent) if SANDBOXES.exists() else []
    # Claude Code keeps every session's transcripts, large tool outputs and task logs under
    # ~/.claude/projects/<slug>/ and /tmp/claude-<uid>/<slug>/. The agent needs its own (a slug that
    # doesn't exist yet); every slug that exists now belongs to another session, e.g. the operator's.
    own_slug = re.sub(r"[^A-Za-z0-9-]", "-", str(repo))
    other_sessions = [p for p in [*(home / ".claude/projects").glob("*"), *Path("/tmp").glob("claude-*/*")]
                      if p.is_dir() and p.name != own_slug and not repo.is_relative_to(p)]
    data = [p for p in DATA_ROOT.iterdir() if p not in (cache_root, SANDBOXES)] if DATA_ROOT.exists() else []
    deny_read = [ROOT, *sorted(data),
                 *other_videos, *other_sandboxes, *other_sessions]
    # Every path rule is absolute (`//`): a single leading `/` means "relative to the settings
    # file", which for `--settings .claude/settings.json` is .claude/, not the repo.
    deny = [f"Read({_abs(p)}/**)" for p in dict.fromkeys(deny_read)]
    deny += [f"Read({_abs(repo / 'physcoder/engine')}/**)",           # API.md is its interface
             f"Read({_abs(repo.parent / 'store')}/**)"]             # physcoder.store's results, written only by runs
    deny += ["Bash(git push *)", "Bash(git remote *)", "WebFetch", "WebSearch"]
    for d in READ_ONLY_DIRS:
        deny += [f"Edit({_abs(repo / d)}/**)", f"Write({_abs(repo / d)}/**)"]
    fixed = ("program.md", "API.md", "pyproject.toml", ".gitignore", ".claude/**", "experiment.json")
    for f in fixed:
        deny += [f"Edit({_abs(repo / f)})", f"Write({_abs(repo / f)})"]
    python = _python_rules(None)
    allow = [*(f"Edit({_abs(repo / f)})" for f in dict.fromkeys((*editable, "run.log"))),
             *(f"Write({_abs(repo / f)})" for f in dict.fromkeys((*editable, "run.log"))),
             # its run records, by either path: Claude Code matches the path as given, not through the link
             f"Read({_abs(cache_video)}/**)", f"Read({_abs(repo.parent / 'runs')}/**)", f"Read({_abs(repo / 'runs')}/**)",
             python[0], "Bash(git *)", python[1], "Bash(cat *)", "Bash(head *)", *python[2:],
             "Bash(tail *)", "Bash(grep *)", "Bash(ls *)", "Bash(wc *)", "Bash(nvidia-smi *)",
             "Bash(echo *)", "Bash(printf *)", "Bash(cd *)", "Bash(pwd)", "Bash(sed *)", "Bash(find *)",
             "Bash(diff *)", "Bash(sort *)", "Bash(cut *)", "Bash(du *)", "Bash(date)"]
    settings = {"permissions": {"allow": allow, "deny": deny},
                "hooks": {"PostToolUse": [{"matcher": "*", "hooks": [
                    {"type": "command", "command": f"python3 {shlex.quote(str(repo / 'physcoder/clock.py'))} --hook"}]}]}}
    return settings


def _archive(source: str, path: str) -> bytes:
    """A tar of the dev repository's `path`, at a commit or (WORKTREE) in the working tree."""
    if source != WORKTREE:
        return subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar", f"{source}:{path}"],
                              check=True, capture_output=True).stdout
    files = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "-co", "--exclude-standard", "--", path],
                           check=True, capture_output=True, text=True).stdout.split("\0")
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for rel in filter(None, files):
            if (ROOT / rel).is_file():
                tar.add(ROOT / rel, arcname=str(Path(rel).relative_to(path)))
    return buffer.getvalue()


def _read_only(repo: Path, editable: tuple[str, ...] = EDITABLE) -> None:
    tracked = _git(repo, "ls-files").splitlines()
    for rel in tracked:
        if any(rel == e or (e.endswith("/**") and rel.startswith(e[:-2])) for e in editable):
            continue
        p = repo / rel
        p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    for d in READ_ONLY_DIRS:            # no new files either (Python then skips writing __pycache__)
        for root, _, _ in os.walk(repo / d):
            Path(root).chmod(Path(root).stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


# --------------------------------------------------------------------------- #
# The manifest: what an experiment is, and everything that happened to it
# --------------------------------------------------------------------------- #

def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_manifest(base: Path) -> dict:
    return json.loads((base / MANIFEST).read_text())


def write_manifest(base: Path, manifest: dict) -> None:
    tmp = base / (MANIFEST + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=1) + "\n")
    tmp.replace(base / MANIFEST)


def add_event(base: Path, kind: str, **fields) -> dict:
    """Append an event ({"time", "kind", ...}) to the manifest's log; returns it."""
    manifest = read_manifest(base)
    event = {"time": fields.pop("time", None) or now(), "kind": kind, **fields}
    manifest.setdefault("events", []).append(event)
    write_manifest(base, manifest)
    return event


def harness(ref: str) -> dict:
    """The harness version a sandbox is made from: the ref as given, its commit (HEAD for WORKTREE), and `git
    describe` (+worktree for WORKTREE)."""
    commit = _git(ROOT, "rev-parse", f"{'HEAD' if ref == WORKTREE else ref}^{{commit}}")
    describe = _git(ROOT, "describe", "--tags", "--always", commit) + ("+worktree" if ref == WORKTREE else "")
    return {"ref": ref, "commit": commit, "describe": describe, "repo": str(ROOT)}


def _identity() -> tuple[str, str]:
    """(name, email) of the dev repo's last commit: the sandbox repo's committer (the machine's user lookup is
    unreliable, so git can't always work it out)."""
    name, email = _git(ROOT, "log", "-1", "--format=%an%n%ae").splitlines()
    return name, email


# --------------------------------------------------------------------------- #
# The sandbox
# --------------------------------------------------------------------------- #

def create(name: str, ref: str, video_id: int, experiment: dict | None = None, cache_root: Path | None = None) -> Path:
    cache_root = Path(cache_root or config.CACHE_ROOT)
    if not (cache_root / f"video_{video_id:05d}" / "Z" / "z.json").exists():
        raise SystemExit(f"no Z for video {video_id} under {cache_root} (examples/unpack.py unpacks the examples)")
    base = SANDBOXES / name
    if base.exists():
        raise SystemExit(f"{base} exists; pick another name or remove it")
    version = harness(ref)
    source = WORKTREE if ref == WORKTREE else version["commit"]
    repo, runs = base / "repo", base / "runs"
    runs.mkdir(parents=True)
    repo.mkdir()
    # The ref's workspace/ only: a new repository with one commit, so this repository's history, branches and
    # commit messages never reach the agent.
    files = _archive(source, WORKSPACE)
    subprocess.run(["tar", "-x", "-C", str(repo)], input=files, check=True)
    _git(repo, "init", "--quiet", "--initial-branch", f"exp/video{video_id}/{name}")
    author, email = _identity()
    _git(repo, "config", "user.name", author)
    _git(repo, "config", "user.email", email)
    _git(repo, "add", "--all")
    _git(repo, "commit", "--quiet", "-m", f"Harness {version['describe']} ({version['commit'][:12]})")
    (repo / "runs").symlink_to(runs)
    (repo / ".claude").mkdir()
    (repo / ".claude/settings.json").write_text(
        json.dumps(_settings(repo, video_id, cache_root), indent=2) + "\n")
    with open(repo / ".git/info/exclude", "a") as handle:
        handle.write(".claude/\nexperiment.json\n")
    settings = {"name": name, **(experiment or {})}
    if (video_id, cache_root) != (1, config.DEFAULT_CACHE_ROOT):   # another video: the workspace's config reads these
        settings.update(video=video_id, cache_root=str(cache_root))
    (repo / "experiment.json").write_text(json.dumps(settings, indent=1) + "\n")
    _read_only(repo, EDITABLE)
    (repo / "experiment.json").chmod(0o400)
    write_manifest(base, {"name": name, "created": now(), "video": video_id, "cache_root": str(cache_root),
                          "harness": version,
                          "sandbox_commit": _git(repo, "rev-parse", "HEAD"), "experiment": settings,
                          "editable": list(EDITABLE),
                          "agent": None, "events": []})
    add_event(base, "created", settings_sha256=_sha256(repo / ".claude/settings.json"))
    return repo


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def add_experiment_args(ap: argparse.ArgumentParser) -> None:
    """The sandbox's arguments: name, ref, video and the session settings (physcoder.config.EXPERIMENT)."""
    ap.add_argument("name")
    ap.add_argument("--ref", default="HEAD", help=f"tag or commit the branch starts from ({WORKTREE}: the working tree, "
                    "uncommitted work included)")
    ap.add_argument("--video", type=int, default=1)
    ap.add_argument("--cache-root", type=Path, help=f"the video's dataset cache, $PHYSCODER_DATA/built/<set>/cache "
                    f"(default {config.DEFAULT_CACHE_ROOT})")
    ap.add_argument("--budget", type=float, dest="budget_s", help=f"default {config.EXPERIMENT['budget_s']} s")
    ap.add_argument("--kill", type=float, dest="kill_s", help=f"default {config.EXPERIMENT['kill_s']} s")
    ap.add_argument("--session-timeout", type=float, dest="session_timeout_s",
                    help="the session's time limit, s (default none)")
    ap.add_argument("--free", action="append", default=[], metavar="NAME",
                    help="mark a simulator parameter free (repeatable); see physcoder.config.SIMULATOR")
    ap.add_argument("--fix", action="append", default=[], metavar="NAME",
                    help="mark a simulator parameter fixed (repeatable)")


def experiment_settings(a: argparse.Namespace) -> dict:
    """experiment.json's settings from parsed `add_experiment_args` arguments."""
    experiment = {k: v for k, v in vars(a).items()
                  if k in config.EXPERIMENT and k not in ("name", "video", "cache_root")
                  and v is not None}
    if a.free or a.fix:
        known = set(config.SIMULATOR["parameters"])
        unknown = sorted(set(a.free + a.fix) - known)
        if unknown or set(a.free) & set(a.fix):
            raise SystemExit(f"--free/--fix: unknown {unknown}, or named in both: {sorted(set(a.free) & set(a.fix))}")
        if set(a.free) & set(config.SIMULATOR_LEVEL):
            raise SystemExit(f"--free: {sorted(set(a.free) & set(config.SIMULATOR_LEVEL))} are simulator-level "
                             "settings, which are fixed")
        experiment["parameter_status"] = {**{n: "free" for n in a.free}, **{n: "fixed" for n in a.fix}}
    return experiment


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_experiment_args(ap)
    a = ap.parse_args()
    repo = create(a.name, a.ref, a.video, experiment_settings(a), a.cache_root)
    print(f"sandbox: {repo}")
    print(f"branch:  {_git(repo, 'branch', '--show-current')} at {_git(repo, 'rev-parse', '--short', 'HEAD')}")
    print(f"experiment: {(repo / 'experiment.json').read_text().strip()}")
    # A folder nobody has trusted yet has its project allow rules ignored (its deny rules still
    # apply), so the rules are also passed with --settings, which needs no trust.
    flags = "--settings .claude/settings.json --strict-mcp-config"
    print(f"start, supervised:  cd {repo} && claude {flags}")
    prompt = PROMPT
    print(f"start, unattended:  cd {repo} && claude -p {json.dumps(prompt)} --permission-mode dontAsk {flags}")


if __name__ == "__main__":
    main()
