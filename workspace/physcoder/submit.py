"""submit(reconstruction): check (S, C), keep it, have E score it, log it as a submission, print the score.

The only way a run produces a score. Each call is a submission, logged in `runs/submissions.tsv` (`physcoder.clock`): the
session's result is its best submission within the budget. It writes into the run directory (`physcoder.record.run_dir()`,
`runs/<NNN>/`):

    reconstruction.pkl  the reconstruction (S, C) as passed (`Reconstruction.load`); E is recomputed from it alone
    scene.json          the same, readable: every object (dynamic or static, its pieces), scales, initial states,
                        materials, gravity's direction, the camera, the simulator's settings, the code version
    summary.json        the score, timings, how many step calls were reused, the code version, and
                        config_departures: each `fixed` parameter whose value differs from its default
    calls.jsonl, calls/ every step's call and output (physcoder.record)
    code/               the method's files as the run started (physcoder.record)
    view/               images made on request: `python -m physcoder.view <run_dir> <obs>`

and prints a summary last in the log, its score first. total_seconds is a from-scratch time: the process's wall time
plus the seconds every reused step call took when it ran (physcoder.record). A submission counts only if it is within the
experiment's budget_s; one over it is logged as over_budget. PHYSCODER_SUBMITTED_BY says who submitted (the harness sets
"baseline" or "harness"; "agent" by default).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from . import clock, config, record
from .data import load_Z
from .engine.types import MATERIAL_PARAMETERS
from .checks import check
from .scene import Reconstruction


def _process_seconds() -> float | None:
    """Wall time since this process started (Linux), so the total includes imports and every step."""
    try:
        with open("/proc/self/stat") as handle:
            start_ticks = int(handle.read().rsplit(")", 1)[1].split()[19])
        with open("/proc/stat") as handle:
            boot = next(int(line.split()[1]) for line in handle if line.startswith("btime"))
        return time.time() - (boot + start_ticks / os.sysconf("SC_CLK_TCK"))
    except (OSError, ValueError, IndexError, StopIteration):
        return None


def _z_sha256(Z) -> str:
    return hashlib.sha256((Z.root / "z.json").read_bytes()).hexdigest()


def _scene_doc(Z, rec: Reconstruction) -> dict:
    """scene.json: the reconstruction as readable data (meshes and hulls by their sizes only)."""
    def piece(p):
        return {"kind": p.kind, **({"points": len(p.points)} if p.points is not None else {}),
                **({"size": p.size.tolist()} if p.size is not None else {})}
    objects = [{"label": s.label, "static": s.static,
                "visual": {"vertices": len(s.visual[0]), "faces": len(s.visual[1])},
                "collision": [piece(p) for p in s.collision],
                **({} if s.static else {"scale": float(rec.scales[s.label]),
                                        "q0": np.asarray(rec.states[s.label][0]).tolist(),
                                        "qd0": np.asarray(rec.states[s.label][1]).tolist()})}
               for s in rec.shapes]
    cam = rec.camera
    return {"format": "physcoder-scene/5", "video_id": Z.video_id, "dataset": rec.dataset, "z_manifest_sha256": _z_sha256(Z),
            "simulator": config.simulator_for(Z.dataset), "frame": "world", "down": np.asarray(rec.down).tolist(),
            "objects": objects, "materials": rec.materials.as_dict(),
            "camera": {"height": cam.height, "width": cam.width, "intrinsics": cam.intrinsics.tolist(),
                       "extrinsics": cam.extrinsics.tolist()},
            "code": record.git_version()}


def load_scene(run_dir) -> tuple:
    """(Z, reconstruction): the reconstruction a run scored, read back from its reconstruction.pkl, and its video's Z."""
    run_dir = Path(run_dir)
    doc = json.loads((run_dir / "scene.json").read_text())
    Z = load_Z(doc["video_id"])
    if _z_sha256(Z) != doc["z_manifest_sha256"]:
        raise ValueError(f"{run_dir} was scored against another Z than {Z.root} (PHYSCODER_CACHE_ROOT selects the dataset)")
    return Z, Reconstruction.load(run_dir / "reconstruction.pkl")


def config_departures(Z, materials, repo=None) -> list[dict]:
    """Each value of a `fixed` per-candidate parameter that differs from its default (physcoder.config).

    One entry {parameter, row, value, default} per row. Not enforced: recorded so a run shows whether
    the method kept to the config.
    """
    out = []
    for name, entry in config.simulator_for(Z.dataset, repo).items():
        if entry["free"] or name not in MATERIAL_PARAMETERS or name not in materials.names:
            continue
        default = np.asarray(entry["default"], dtype=np.float64)
        for label, value in zip(materials.rows(name), getattr(materials, name)):
            if not np.allclose(value, default, rtol=1e-9, atol=1e-12):
                out.append({"parameter": name, "row": label, "value": np.asarray(value).tolist(),
                            "default": default.tolist()})
    return out


def submit(reconstruction: Reconstruction, *, Z=None) -> float:
    """Score the reconstruction (S, C) and print `score: ...`. Returns the score.

    Every one of Z's bodies must be in it, as a dynamic object (with its scale and initial state) or held still
    (`Shape.fixed`); Z's dynamic bodies (`Z.scored`) must be dynamic. Raises if anything is missing or malformed (the
    run then counts as a crash).
    """
    Z = load_Z() if Z is None else Z
    check(Z, reconstruction)
    reused = record.reused()
    process = _process_seconds()
    timing = {"total_seconds": None if process is None else process + reused["seconds"], "process_seconds": process,
              "reused_calls": reused["calls"], "reused_seconds": reused["seconds"], "reuse_off": reused["off"]}
    by = os.environ.get("PHYSCODER_SUBMITTED_BY", "agent")
    reply = keep(Z, reconstruction, record.run_dir(), config.RUNS_ROOT, config.experiment(), timing, by)
    print(reply["printed"], end="", flush=True)
    return reply["score"]


def keep(Z, reconstruction: Reconstruction, out, runs, settings: dict, timing: dict, by: str, table_dir=None,
         repo=None) -> dict:
    """Keep a checked reconstruction in the run folder `out` (None: a new folder under `runs`), have E score it, and log
    it in `runs`. Returns {"score", "printed"}: the summary a run prints. E's feedback table goes to `table_dir`
    (default `out`). `repo`: the sandbox whose experiment sets the
    parameters' statuses (default: this one's)."""
    from .evaluate import evaluate, per_body
    t0 = time.time()
    runs = Path(runs)
    if out is None:
        runs.mkdir(parents=True, exist_ok=True)
        n = max([int(p.name) for p in runs.iterdir() if p.name.isdigit()], default=0) + 1
        out = runs / f"{n:03d}"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    reconstruction.save(out / "reconstruction.pkl")
    (out / "scene.json").write_text(json.dumps(_scene_doc(Z, reconstruction), indent=1, default=str))
    table_dir = Path(table_dir or out)
    table_dir.mkdir(parents=True, exist_ok=True)
    ev = evaluate(Z, reconstruction, table_dir)
    table = ev.pop("table")
    departures = config_departures(Z, reconstruction.materials, repo)
    total = timing["total_seconds"]
    summary = {"score": ev["score"], "valid": ev["valid"], "eval_seconds": ev["seconds"],
               "n_scored": ev["n_scored"], "n_cells": ev["n_cells"],
               "per_body": {b: {k: (round(float(v), 6) if np.isfinite(v) else None) for k, v in row.items()}
                            for b, row in per_body(table).iterrows()},
               "step": (reconstruction.step if getattr(reconstruction, "step", None) is not None
                        else config.simulator_for(reconstruction.dataset)["step"]["default"]),       # the step E simulated at
               "config_departures": departures, "submit_seconds": time.time() - t0, **timing,
               "run_dir": str(out), "code": record.git_version()}
    budget = settings["budget_s"]
    counts = "yes" if total is None or budget is None or total <= budget else "over_budget"
    name = os.path.relpath(out.resolve(), runs.resolve()) if out.resolve().is_relative_to(runs.resolve()) else str(out)
    row = clock.log(runs, ev["score"], total, counts, by, name)
    summary["submission"] = {"n": row["n"], "counts": counts, "budget_s": budget}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    top = clock.best(runs)
    shown = name if Path(name).is_absolute() else f"runs/{name}"
    lines = ["---\n", f"score:          {ev['score']:.6f}\n", f"scored_cells:   {ev['n_scored']} / {ev['n_cells']}\n",
             f"config_departures: {len(departures)}\n", f"reused_calls:   {timing['reused_calls']}\n",
             f"eval_seconds:   {ev['seconds']:.1f}\n"]
    lines.append(f"total_seconds:  {total:.1f}\n" if total is not None else "total_seconds:  unknown\n")
    lines.append(f"run_dir:        {shown}\n")
    lines.append(f"submission:     {row['n']} ({'counts' if counts == 'yes' else f'over the budget of {budget:.0f} s: it does not count'})\n")
    lines.append(f"best_so_far:    {top['e']:.6f} (submission {top['n']}, run runs/{top['run']})\n" if top else "best_so_far:    none\n")
    return {"score": ev["score"], "printed": "".join(lines)}
