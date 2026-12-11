"""The feedback table, and E.

    table = feedback_table(model, obs)                 # one row per (observation, body), as a pandas DataFrame
    result = evaluate(Z, reconstruction, out_dir)      # E: the score, and out_dir/feedback_table.tsv

The feedback table compares a model's drawing with the observations, cell by cell. A step uses it for its
diagnostics and E for its feedback, so the two read the same way. Its columns:
- observation, body: which of Z's observations, and which object;
- obs_px, drawn_px: the pixels of the observed mask and of the drawn silhouette (coverage at least 0.5);
- iou: the soft IoU of the drawn coverage and the observed mask, intersection / union; NaN where neither has a pixel;
- obs_cx, obs_cy, obs_x0, obs_y0, obs_x1, obs_y1, and the same for drawn: each mask's centroid, and its first and
  last column (x) and row (y), NaN where it is empty;
- depth_diff, depth_abs_err: over the pixels both drawn and observed where the observed depth is known, the mean of
  drawn minus observed depth (m; positive: drawn behind what was seen) and the mean of its absolute value;
- lowest_point: the height of the object's lowest collision point above the floor (m; negative: below it);
- overlap, overlap_with, overlap_share: how far the object sinks into another object at that observation, the other
  object, and that depth as a share of the thinner of the two objects' smallest dimension (the floor and other
  unbounded or flat surfaces have none: the object's own is used). Over the object's pairs, the one with the largest
  share; 0, "" and 0 where it overlaps nothing. The depth is `physcoder.engine.geometry.overlaps`', measured with at most
  OVERLAP_POINTS points of each surface. Contacts in the simulator are soft, so objects that touch overlap a little
  and briefly during impacts; an overlap above OVERLAP_WARN of the thinner object, held over many observations,
  means objects are sinking into each other. It is reported, not scored;
- overlap_held_s: how long (s) the overlap this observation belongs to lasts: the run of consecutive observations
  where the object stays above OVERLAP_WARN with the same other object, from its first observation to one spacing
  after its last (one observation alone: one spacing); 0 below OVERLAP_WARN; NaN for a model posed observation by
  observation (a step's), which has no times. An impact's overlap clears within a few of the contact's time
  constants (solref[0], 0.05 s by default); one held much longer is objects sunk into each other.
Pixel counts and positions are in Z's pixels, whatever the camera's window and factor, so a step's table reads on
E's scale: through a window, the same numbers wherever the drawing falls inside it; at a smaller factor, close to
them. Where an object not drawn is seen nearer than the drawing (`Z.observe`'s "occluders"), the drawing is left out, as in
the pixel loss; E draws every object, so this only matters for a step's table of a body drawn alone.

E runs the reconstruction's model from its initial states at Z's observation times, draws it through its camera's
first view (the videos' cameras don't move), and makes its feedback table of the moving bodies (`Z.scored`) and of the
static bodies Z gives as meshes (`Z.scenery`), each held still where the reconstruction holds it. The score is the mean
IoU over the moving bodies' cells and the mean over the static bodies' cells, weighted equally (over the cells where IoU
is defined; a video with no static body scores its moving bodies alone).
"""
from __future__ import annotations

import time
import weakref
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import trimesh

from .checks import check
from .engine import geometry
from .scene import Camera, Reconstruction, Shape

OVERLAP_POINTS = 2000
"""The most points of an object's surface the overlap columns test: its mesh's convex hull's vertices (the extremes,
where it first reaches into another object), then points spread evenly over its area (seeded). A mesh with fewer
vertices is tested whole. Meshes can have hundreds of thousands of vertices, which would run the GPU out of memory."""

OVERLAP_WARN = 0.10
"""The overlap share (`overlap_share`) above which objects are sinking into each other rather than touching: a tenth
of the thinner object's smallest dimension. Physics engines scale their contact tolerances with object size; scene
reconstruction work flags penetrations of 1 to 2 cm, about a tenth of a tabletop object's thickness. A guide for
reading the table; nothing is enforced."""

OCCLUSION_MARGIN = 0.02
"""How much nearer than a drawn body an object not drawn must be seen to count as hiding it: room for depth noise."""


_SAMPLED = weakref.WeakKeyDictionary()                  # Shape -> its sampled stand-in, as geometry caches its planes


def feedback_table(model, obs, **override) -> pd.DataFrame:
    """The feedback table of a model against `obs`, `Z.observe` of the model's objects through its camera. The
    parameters can be overridden as in a call, without a candidate axis."""
    p = {**model.params, **override}
    with torch.no_grad():
        pred = model(**override)
    q = pred["q"]
    if np.ndim(q) != 3:
        raise ValueError("the feedback table takes one prediction, without a candidate axis")
    with torch.no_grad():
        drawn = pred["masks"] * (1 - _hidden(pred, obs)[:, None])                         # (T, B, h, w)
        observed = obs["masks"]
        o, r = observed > 0.5, drawn >= 0.5
        both = drawn * observed
        sums = lambda a: a.sum((-2, -1)).double().cpu().numpy()
        inter, union = sums(both), sums(drawn + observed - both)
        obs_px, drawn_px = sums(o), sums(r)
        valid = torch.isfinite(obs["depth"]) & (obs["depth"] > 0)
        seen = r & o & valid[:, None]
        gap = torch.nan_to_num(pred["depth"] - obs["depth"])[:, None].double()
        n = sums(seen)
        with np.errstate(invalid="ignore", divide="ignore"):
            iou = np.where((obs_px > 0) | (drawn_px > 0), inter / union, np.nan)
            depth_diff = np.where(n > 0, sums(gap * seen) / n, np.nan)
            depth_abs = np.where(n > 0, sums(gap.abs() * seen) / n, np.nan)
        floor = next((pc.points for s in model.static for pc in s.collision if pc.kind == "plane"), (0.0, 0.0, 1.0, 0.0))
        lowest = geometry.lowest_points(model.dynamic, p["scale"], q, floor).cpu().numpy()
        overlap, overlap_with, overlap_share = _overlaps(model, p["scale"], q)
        held = _held(overlap_with, overlap_share, getattr(model, "times", None))
    camera = model.camera
    f = camera.factor
    corners = np.zeros((len(camera), 2), dtype=int) if camera.corners is None else camera.corners
    T, B = iou.shape
    columns = {"observation": np.repeat(camera.frames, B), "body": np.tile(model.labels, T),
               "obs_px": obs_px * f * f, "drawn_px": drawn_px * f * f, "iou": iou}
    for prefix, m in (("obs", o), ("drawn", r)):
        for key, v in _extent(m, corners, f).items():
            columns[f"{prefix}_{key}"] = v
    columns.update(depth_diff=depth_diff, depth_abs_err=depth_abs, lowest_point=lowest, overlap=overlap,
                   overlap_with=overlap_with, overlap_share=overlap_share, overlap_held_s=held)
    return pd.DataFrame({k: np.asarray(v).reshape(-1) if np.ndim(v) else v for k, v in columns.items()})


def _overlaps(model, scale, q):
    """(T, B) each dynamic object's deepest overlap (m) with another object, (T, B) that object's label, and (T, B)
    the depth as a share of the thinner of the two's smallest dimension; of the object's pairs, the largest share.
    Pairs in `geometry.overlaps`' order: every two dynamic objects, then each dynamic object with each static one."""
    dynamic, static = [_sampled(s) for s in model.dynamic], [_sampled(s) for s in model.static]
    s = np.asarray(scale.detach().cpu() if torch.is_tensor(scale) else scale, dtype=np.float64).reshape(-1)
    T, B = np.shape(q)[0], len(dynamic)
    depth = geometry.overlaps(dynamic, s, q, static).cpu().numpy() if B else np.zeros((T, 0))
    thin = [_thinnest(sh, s[i]) for i, sh in enumerate(dynamic)] + [_thinnest(sh, 1.0) for sh in static]
    labels = [sh.label for sh in dynamic] + [sh.label for sh in static]
    pairs = [(i, j) for i in range(B) for j in range(i + 1, B)] + [(i, B + k) for k in range(len(static)) for i in range(B)]
    overlap, share = np.zeros((T, B)), np.zeros((T, B))
    other = np.full((T, B), "", dtype=object)
    for k, (i, j) in enumerate(pairs):
        size = min(x for x in (thin[i], thin[j]) if x is not None) if thin[i] or thin[j] else None
        if size is None:
            continue
        d = depth[:, k]
        for a, b in ((i, j), (j, i)):
            if a >= B:                                  # a static object has no row
                continue
            better = d / size > share[:, a]
            overlap[better, a], share[better, a], other[better, a] = d[better], d[better] / size, labels[b]
    return overlap, other, share


def _held(other, share, times):
    """(T, B) how long (s) each observation's overlap lasts: the run of consecutive observations above OVERLAP_WARN
    with the same other object, first observation to one spacing after the last; 0 below OVERLAP_WARN; NaN without
    times."""
    T, B = share.shape
    if times is None:
        return np.full((T, B), np.nan)
    t = np.asarray(times, dtype=np.float64)
    spacing = float(np.median(np.diff(t))) if T > 1 else 0.0
    out = np.zeros((T, B))
    for b in range(B):
        start = None
        for k in range(T + 1):
            on = k < T and share[k, b] > OVERLAP_WARN
            same = on and start is not None and other[k, b] == other[start, b]
            if start is not None and not same:                   # the run from start to k - 1 ends
                out[start:k, b] = t[k - 1] - t[start] + spacing
                start = None
            if on and start is None:
                start = k
    return out


def _sampled(shape):
    """The shape as the overlap columns test it: at most OVERLAP_POINTS points of its surface (as `vis_ref_glob`'s
    overlap term does), its collision pieces unchanged. Cached per shape."""
    v, f = shape.visual
    if len(v) <= OVERLAP_POINTS or not len(f):
        return shape
    if shape not in _SAMPLED:
        mesh = trimesh.Trimesh(v, f, process=False)
        hull = np.asarray(mesh.convex_hull.vertices)
        if len(hull) >= OVERLAP_POINTS:
            points = hull[np.linspace(0, len(hull) - 1, OVERLAP_POINTS).astype(int)]
        else:
            points = np.concatenate([hull, np.asarray(trimesh.sample.sample_surface(mesh, OVERLAP_POINTS - len(hull), seed=0)[0])])
        _SAMPLED[shape] = Shape(shape.label, (points, np.zeros((0, 3), dtype=np.int64)), shape.collision, shape.static)
    return _SAMPLED[shape]


def _thinnest(shape, scale):
    """An object's smallest dimension (m) at `scale`, from its drawn mesh; None for the floor and other unbounded or
    flat surfaces."""
    if any(p.kind == "plane" for p in shape.collision) or not len(shape.visual[0]):
        return None
    t = float(np.ptp(np.asarray(shape.visual[0], dtype=np.float64), 0).min()) * scale
    return t if t > 1e-6 else None


def evaluate(Z, rec: Reconstruction, out_dir) -> dict:
    """E: score a reconstruction (S, C), and write its feedback table to `<out_dir>/feedback_table.tsv`.

    Reads only (S, C): the shapes, scales, initial states, materials, camera and gravity's direction. Returns {"score":
    the mean IoU, "n_scored": the cells it is a mean over, "n_cells", "valid": whether the simulation stayed finite and
    near, "seconds", "table": the feedback table}.
    """
    t0 = time.time()
    check(Z, rec)
    T = Z.n_obs
    first = rec.camera.at([0])
    still = Camera(np.repeat(first.intrinsics, T, 0), np.repeat(first.extrinsics, T, 0), Z.height, Z.width)
    model = replace(rec, camera=still).model(Z.observation_times)
    fixed = [s.label for s in model.static if s.label in Z.bodies]
    if any(b in Z.scenery for b in fixed):
        drawn = _with_scenery_drawn(model, rec, still, Z)
        held = [s.label for s in drawn.static if s.label in Z.bodies]
        table = feedback_table(drawn, Z.observe(drawn.labels, still, static=held))
        table = table[table["body"].isin(Z.scored + [b for b in Z.scenery if b in drawn.labels])].reset_index(drop=True)
    else:
        table = feedback_table(model, Z.observe(model.labels, still, static=fixed))
        table = table[table["body"].isin(Z.scored)].reset_index(drop=True)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "feedback_table.tsv", sep="\t", index=False, float_format="%.6g")
    scored = table["iou"].notna()
    if not scored.any():
        raise RuntimeError("no (observation, body) cell has an observed or a drawn mask: nothing to score")
    score = float(table["iou"][scored].mean())
    moving = scored & table["body"].isin(Z.scored)
    scenery = scored & ~table["body"].isin(Z.scored)
    if moving.any() and scenery.any():                  # the moving bodies' cells and the static bodies' cells count half each
        score = 0.5 * float(table["iou"][moving].mean()) + 0.5 * float(table["iou"][scenery].mean())
    return {"score": score, "n_scored": int(scored.sum()), "n_cells": len(table),
            "valid": bool(model.trajectory()["valid"]), "seconds": time.time() - t0, "table": table}


def _with_scenery_drawn(model, rec, camera, Z):
    """The simulated model as a posed one, its dynamic bodies at their simulated poses and each of Z's
    static bodies the reconstruction holds still turned into a body of its own, posed where it is held (its mesh about
    its centroid, scale 1), so it is drawn with a mask and scored. Other static objects (the ground, fitted surfaces)
    stay static, as occluders."""
    from .scene import Piece, SceneModel
    q = np.asarray(model.trajectory()["q"], dtype=np.float64)
    T = q.shape[0]
    shapes, scales, poses = [], {}, {}
    for i, label in enumerate(model.labels):
        shape = next(s for s in rec.shapes if s.label == label and not s.static)
        shapes.append(shape); scales[label] = float(rec.scales[label]); poses[label] = q[:, i]
    for s in model.static:
        if s.label in Z.scenery:
            v, f = s.visual
            c = np.asarray(v, dtype=np.float64).mean(0)
            pieces = [Piece("hull", points=np.asarray(p.points, dtype=np.float64) - c) for p in s.collision if p.kind == "hull"]
            shapes.append(Shape(s.label, (np.asarray(v, dtype=np.float64) - c, f), pieces or [Piece("sphere", size=[1e-3])]))
            scales[s.label] = 1.0
            poses[s.label] = np.tile(np.r_[c, 0.0, 0.0, 0.0, 1.0], (T, 1))
        else:
            shapes.append(s)
    return SceneModel(shapes, scales, camera, poses=poses)


def _extent(masks, corners, factor) -> dict:
    """Each mask's centroid (cx, cy) and first and last column and row (x0, y0, x1, y1) in Z's pixels, (T, B) each,
    NaN where it is empty. masks (T, B, h, w) bool, in a window with top-left pixels `corners` (T, 2) at an image
    `factor` times smaller than Z's."""
    T, B, h, w = masks.shape
    n = masks.sum((-2, -1)).double()
    cols, rows = masks.any(-2), masks.any(-1)
    xs = torch.arange(w, device=masks.device, dtype=torch.float64)
    ys = torch.arange(h, device=masks.device, dtype=torch.float64)
    at = {"cx": (masks.sum(-2).double() * xs).sum(-1) / n, "cy": (masks.sum(-1).double() * ys).sum(-1) / n,
          "x0": cols.double().argmax(-1).double(), "y0": rows.double().argmax(-1).double(),
          "x1": w - 1 - cols.flip(-1).double().argmax(-1).double(),
          "y1": h - 1 - rows.flip(-1).double().argmax(-1).double()}
    empty = (n == 0).cpu().numpy()
    row, col = corners[:, 0, None], corners[:, 1, None]
    out = {}
    for key, v in at.items():                            # back to Z's pixels: the window's corner, then the factor
        v = v.cpu().numpy() + (col if "x" in key else row)
        v = v * factor + {"c": (factor - 1) / 2, "0": 0, "1": factor - 1}[key[0] if key[0] == "c" else key[1]]
        v[empty] = np.nan
        out[key] = v
    return out


def _hidden(pred, obs):
    """(..., T, h, w) what the drawing is left out of: where an object seen but not drawn (`Z.observe`'s "occluders") is
    seen nearer than the object is drawn there, in the edge-filled depth. E draws every object, so for E itself nothing
    is; a step's table of a body drawn alone leaves out what may hide it, as its loss does."""
    seen, drawn = obs["filled"], pred["depth"]
    return obs["occluders"] * ((drawn > 0) & (seen > 0) & (seen < drawn - OCCLUSION_MARGIN))


def per_body(table: pd.DataFrame) -> pd.DataFrame:
    """Each scored body's mean of every numeric column over its observations (empty cells left out)."""
    return table.drop(columns=["observation"]).groupby("body").mean(numeric_only=True)
