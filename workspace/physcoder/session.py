"""The session's settings, clock and submissions. Fixed.

    python -m physcoder.session status

prints the video and its cache folder (Z in `Z/`, the frames in `frames/`), the time budget a submission must be
within, the run command's kill time, the session clock, and every submission so far (`runs/submissions.tsv`, written
by `submit()`), with the best that counts.
"""
from __future__ import annotations

import argparse

from . import clock, config


def status() -> str:
    settings = config.experiment()
    video = config.DEFAULT_VIDEO_ID
    cache = config.CACHE_ROOT / f"video_{video:05d}"
    limit = settings["session_timeout_s"]
    lines = [f"video:          {video}",
             f"cache folder:   {cache}  (Z in Z/, the frames in frames/)",
             "budget:         " + ("none" if settings["budget_s"] is None else f"{settings['budget_s']:.0f} s from scratch (total_seconds) for a submission to count"),
             f"kill:           {settings['kill_s']:.0f} s (the run command's timeout)",
             f"session limit:  {'none' if limit is None else f'{limit / 60:.0f} min'}",
             f"cpu cores:      {config.cores()} (the simulator runs one candidate per core at a time)",
             f"clock:          {clock.time_line() or 'not running'}"]
    done = clock.submissions(config.RUNS_ROOT)
    top = clock.best(config.RUNS_ROOT)
    lines.append(f"submissions:    {len(done)}" + (f"; best that counts: E {top['e']:.6f}, submission {top['n']}, run "
                                                   f"runs/{top['run']}" if top else "; none counts yet"))
    for r in done:
        lines.append(f"  {r['n']:3d}  {r['time']}  E {r['e']:.6f}  {r['total_s'] or '?':>7s} s  {r['counts']:11s}  "
                     f"{r['by']:8s}  runs/{r['run']}")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m physcoder.session", description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["status"])
    ap.parse_args(argv)
    print(status())


if __name__ == "__main__":
    main()
