"""Step 2, scale: each body's isotropic scale, and its pose at one observation (its anchor, which pose tracks from).

Each body is fitted on its own at one observation, by CMA-ES over position, rotation and log scale. Scale is one
factor for all three axes: a body's proportions are its unit mesh's.

1. Initialisation (`start`): the observation (`frame`, by default where the body's mask is largest), and a start from
   that observation's points alone: their median as the position, their principal axes as the orientation, and their
   longest principal extent over the mesh's longest side as the scale. The mesh's own principal axes (`mesh_axes`) can
   lie along the points' in 24 ways (`axis_turns`), every order and direction.
2. Loss (`loss`): the pixel loss (`losses.pixel`) of the body drawn alone, in a window around it, against its
   mask (the pixels where another object is seen nearer left out, `losses.hidden`) and the observed depth.
3. Search (`search`): all 24 starts are scored, and CMA-ES searches from the best `restarts` of them. Poses are
   body-to-camera: the body is drawn through the camera placed at the world's origin (`at_origin`).

The steps, one call each per body: `start(Z, body, frame=None)`, then `search(Z, body, start, camera, seed, restarts,
population, generations, steps, bounds)`, with surfaces' camera; the settings default to the constants below.
`search` returns (scale (float), anchor ({"frame": int, "pose": (4, 4)}, the pose found at that observation,
body-to-camera)).

Acceptance (`search`): the fit found is checked as the images measure it (`GATE`: visible IoU and depth error) at its
observation and, for a static body, at others too, since it keeps one pose. A fit that fails is searched for again, with
more restarts and (static bodies) from other observations, and the best candidate kept.

Diagnostics: `start`'s "obs", "px" (its mask's pixels) and the starting "scale"; `search`'s
"scale" found, "x_start" (its ratio to the start), the visible "iou" and "depth_gap" there, "gate" (passed or not, and
each candidate's quality per observation checked), and "restarts", each restart's start, loss and scale. Restarts that end at different scales with similar losses mean the view is ambiguous: another
observation (`frame`), or more restarts, may settle it. And "look": the paths of three images of the body at its anchor
(`looks`: the agreement map, the mesh inserted, the frame), to open with the Read tool. Look at them for every body: a
search can settle in a bad local optimum (upside down, turned, too big and too near) with a fair IoU, and pose tracks
from this anchor, so a wrong one spoils the whole track. If it has, start it again another way: from another
observation (`frame`), with more `restarts`, or from a start of your own.
"""
import itertools

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial.transform import Rotation

from physcoder.record import folder, note, step
from physcoder.scene import Camera, SceneModel
from . import looks, losses

ERODE_PX = 2
"""The mask is eroded by this many pixels before its points are taken: its edge pixels often take the background's
depth."""

STEPS = {"position": 0.1, "rotation": 0.5, "log_scale": 0.25}
"""CMA-ES's unit step per coordinate: position as a fraction of the body's starting size, rotation (rad), log scale."""

BOUNDS = {"position": 0.5, "rotation": np.pi, "log_scale": float(np.log(8.0))}
"""How far the search may go from a start: position as a fraction of the starting size, rotation (rad), log scale."""

POPULATION, GENERATIONS, RESTARTS, SEED = 64, 60, 4, 0
"""CMA-ES's population and most generations per restart, how many of the best starts it searches from, its seed:
`search`'s defaults."""

GATE = {"iou": 0.85, "gap": 0.03}
"""The quality a fit must reach (`quality`, as the step's images measure it) at every observation checked: visible IoU at
least `iou`, and a median depth gap where drawn and mask agree of at most `gap` (a share of the depth). Below it,
`search` searches again (see there). Loosen it for a body the mask or mesh can't fit better; tighten it to search
harder."""

GATE_FRAMES, GATE_STARTS = 4, 2
"""A static body's fit is checked at this many more observations (it keeps its pose at all of them), and, when it fails
the gate, searched again from this many more observations."""

PATIENCE = (10, 1e-3)
"""A restart stops after this many generations without improving its best loss by this fraction."""

WINDOW_MARGIN = (0.5, 16)
"""Each body is drawn only in a window around it (`Z.window`): its largest mask box over the clip, grown by this
fraction of its size, plus these pixels, on each side."""


# 1. Initialisation

@step
def start(Z, body, frame=None):
    """Where the search for `body` starts: the observation (`frame`; None: where its mask is largest), and the position,
    axes and scale its points give.

    Returns {"frame", "mask_px", "n_points", "centre" (3,) and "axes" (3, 3, columns the principal axes), both camera
    frame, "scale" (None with fewer than 10 points), "size" (the starting size)}.
    """
    masks = np.asarray(Z.masks(body))
    area = masks.sum((1, 2))
    frame = int(np.argmax(area)) if frame is None else int(frame)
    mask = masks[frame]
    inner = binary_erosion(mask, iterations=ERODE_PX)
    E = np.asarray(Z.camera.extrinsics)[frame]
    points = np.asarray(Z.points[frame][inner if inner.sum() >= 10 else mask], dtype=np.float64)
    points = points[np.isfinite(points).all(1)] @ E[:3, :3].T + E[:3, 3]
    out = {"frame": frame, "mask_px": int(area[frame]), "n_points": len(points),
           "centre": None, "axes": None, "scale": None, "size": None}
    note("obs", frame)
    note("px", out["mask_px"])
    if len(points) < 10:
        note("scale", None)
        return out
    vertices = next(s for s in Z.shapes() if s.label == body).visual[0]
    side = float(np.max(vertices.max(0) - vertices.min(0)))
    centred = points - points.mean(axis=0)
    sample = centred[np.random.default_rng(0).choice(len(centred), min(20000, len(centred)), replace=False)]
    axes = np.linalg.svd(sample, full_matrices=False)[2].T
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    projected = centred @ axes
    longest = float(np.max(np.percentile(projected, 99, axis=0) - np.percentile(projected, 1, axis=0)))
    out.update(centre=np.median(points, axis=0), axes=axes, scale=longest / side, size=longest)
    note("scale", round(out["scale"], 4))
    return out


def mesh_axes(Z, body):
    """(3, 3), columns the principal axes of the body's unit mesh (PCA of its surface, longest spread first,
    right-handed), in the mesh's coordinates."""
    import trimesh
    v, f = next(s for s in Z.shapes() if s.label == body).visual
    points = trimesh.sample.sample_surface(trimesh.Trimesh(v, f, process=False), 20000, seed=0)[0]
    axes = np.linalg.svd(points - points.mean(0), full_matrices=False)[2].T
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    return axes


def axis_turns():
    """(24, 3, 3): the rotations taking the coordinate axes onto themselves (signed permutations, determinant 1)."""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            M = np.zeros((3, 3))
            M[range(3), perm] = signs
            if np.linalg.det(M) > 0:
                out.append(M)
    return np.stack(out)


def at_origin(camera):
    """The camera placed at the world's origin (its extrinsics the identity): poses drawn through it are
    body-to-camera."""
    return Camera(camera.intrinsics, np.broadcast_to(np.eye(4), camera.extrinsics.shape), camera.height,
                  camera.width)


# 2. Loss

def loss(model, obs, R, t, s):
    """(P,) the pixel loss of P candidates drawn alone with hard coverage: rotations R (P, 3, 3), positions t (P, 3),
    body-to-camera, and scales s (P,). `model` holds the body at one observation, `obs` its observation."""
    pred = model(position=t[:, None, None], quaternion=Rotation.from_matrix(R).as_quat()[:, None, None],
                 scale=s[:, None], soft=False)
    return losses.pixel(pred, obs).cpu().numpy().astype(np.float64)


# 3. Search

def search_once(Z, body, start, camera, seed, restarts, population, generations, steps, bounds):
    """One search: CMA-ES from the best `restarts` of the 24 starts, over position, rotation and log scale; the best
    candidate seen wins. Returns (scale, pose (4, 4) body-to-camera at start's observation, loss, record per restart)."""
    from cmaes import CMA

    frame, s0, centre = start["frame"], start["scale"], start["centre"]
    if s0 is None:
        raise ValueError(f"{body} has {start['n_points']} points under its mask at observation {frame}: too few to start")
    turns = start["axes"] @ axis_turns() @ mesh_axes(Z, body).T      # the mesh's principal axes onto the points', 24 ways
    corners, size = Z.window([body], WINDOW_MARGIN)
    view = at_origin(camera).at([frame]).cropped(corners[[frame]], size)
    shape = next(s for s in Z.shapes() if s.label == body)
    model = SceneModel([shape], {body: s0}, view, poses={body: np.array([[0, 0, 0, 0, 0, 0, 1.0]])})
    obs = Z.observe([body], view, alone=True)

    def decode(X, turn):
        R = Rotation.from_rotvec(X[:, 3:6] * steps["rotation"]).as_matrix() @ turns[turn]
        return R, centre + X[:, :3] * steps["position"] * start["size"], s0 * np.exp(X[:, 6] * steps["log_scale"])

    start_losses = loss(model, obs, turns, np.tile(centre, (len(turns), 1)), np.full(len(turns), s0))
    unit = np.array([bounds["position"] / steps["position"]] * 3 + [bounds["rotation"] / steps["rotation"]] * 3
                    + [bounds["log_scale"] / steps["log_scale"]])
    best, record = (np.inf, None, None), []
    for turn in np.argsort(start_losses)[:restarts]:
        opt = CMA(mean=np.zeros(7), sigma=1.0, bounds=np.stack([-unit, unit], 1), population_size=population, seed=seed)
        here, stale, ran = (float(start_losses[turn]), np.zeros(7)), 0, 0
        for ran in range(1, generations + 1):
            X = np.array([opt.ask() for _ in range(population)])
            L = loss(model, obs, *decode(X, turn))
            opt.tell(list(zip(X, L)))
            k = int(np.argmin(L))
            stale = 0 if L[k] < here[0] - PATIENCE[1] * abs(here[0]) else stale + 1
            if L[k] < here[0]:
                here = (float(L[k]), X[k].copy())
            if stale >= PATIENCE[0]:
                break
        record.append({"turn": int(turn), "start_loss": round(float(start_losses[turn]), 4),
                       "loss": round(here[0], 4), "scale": round(float(decode(here[1][None], turn)[2][0]), 4),
                       "generations": ran})
        if here[0] < best[0]:
            best = (here[0], here[1], int(turn))
    R, t, s = decode(best[1][None], best[2])
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = R[0], t[0]
    return float(s[0]), pose, best[0], record


def check_frames(Z, body, frame, n_more):
    """`frame`, and up to `n_more` other observations to check a static body's fit at: those with the largest masks,
    spread over the clip (at least an eighth of it apart)."""
    area = np.asarray(Z.mask_area(body))
    out, gap = [frame], max(1, len(area) // 8)
    for f in [int(f) for f in np.argsort(-area, kind="stable") if area[f] > 0]:
        if len(out) > n_more:
            break
        if all(abs(f - g) >= gap for g in out):
            out.append(int(f))
    return out


def quality(Z, body, scale, pose, camera, frame, frames):
    """The fit's quality at `frames` (pose (4, 4) body-to-camera at `frame`; a static body keeps its world pose at the
    others), as the step's images measure it: per observation the visible IoU and the depth gap where both are."""
    E = np.asarray(camera.extrinsics, dtype=np.float64)
    poses = np.stack([E[f] @ np.linalg.inv(E[frame]) @ pose for f in frames])
    drawn, depth, _ = looks._drawn(Z, body, scale, poses, camera, frames)
    om, occ, sd, fd = looks._observed(Z, body, camera, frames)
    rows = []
    for j, f in enumerate(frames):
        c = looks.classify(om[j], drawn[j], depth[j], fd[j], occ[j])
        n = looks.numbers(c, depth[j], sd[j])
        rows.append({"frame": int(f), "iou": round(n["iou"], 3),
                     "gap": None if not np.isfinite(n["gap"]) else round(abs(n["gap"]), 4)})
    return rows


def passes(rows, gate):
    gaps = [r["gap"] for r in rows if r["gap"] is not None]
    return min(r["iou"] for r in rows) >= gate["iou"] and (not gaps or float(np.median(gaps)) <= gate["gap"])


def merit(rows):
    """How good a fit is, to pick among candidates: its mean visible IoU."""
    return float(np.mean([r["iou"] for r in rows]))


@step
def search(Z, body, start, camera, seed=SEED, restarts=RESTARTS, population=POPULATION, generations=GENERATIONS,
           steps=STEPS, bounds=BOUNDS, gate=GATE):
    """The search (`search_once`), then the acceptance test (`GATE`) at start's observation and, for a static body, at
    GATE_FRAMES more; if it fails, the search again with twice the restarts and generations and, for a static body, from
    the next GATE_STARTS best observations too; the candidate with the best `merit` wins. `start` is `start`'s, `camera`
    surfaces'.

    Returns (scale, anchor {"frame", "pose" (4, 4) body-to-camera}).

    Diagnostics: the scale, its ratio to the start's, the visible IoU and depth gap at the anchor, per restart of the first
    search the turn, its start loss, best loss, scale and generations, and "gate": whether the chosen fit passed, and per
    candidate its observation and the quality at each observation checked.
    """
    static = Z.body(body).role == "static"
    s0 = start["scale"]
    first = search_once(Z, body, start, camera, seed, restarts, population, generations, steps, bounds)
    candidates = []

    def add(label, st, result):
        sc, pose, L, _ = result
        rows = quality(Z, body, sc, pose, camera, st["frame"], check_frames(Z, body, st["frame"], GATE_FRAMES if static else 0))
        candidates.append({"label": label, "frame": st["frame"], "scale": sc, "pose": pose, "loss": L, "rows": rows,
                           "passed": passes(rows, gate)})

    add("first", start, first)
    if not candidates[0]["passed"]:
        add("more restarts", start, search_once(Z, body, start, camera, seed + 1, 2 * restarts, population, 2 * generations,
                                                 steps, bounds))
        if static:
            for f in check_frames(Z, body, start["frame"], GATE_STARTS)[1:]:
                other = globals()["start"](Z, body, frame=f)
                if other["scale"] is not None:
                    add(f"from observation {f}", other, search_once(Z, body, other, camera, seed, 2 * restarts, population,
                                                                    2 * generations, steps, bounds))
    chosen = max(candidates, key=lambda c: (c["passed"], merit(c["rows"])))
    s, pose, frame = chosen["scale"], chosen["pose"], chosen["frame"]
    at = chosen["rows"][0]
    note("scale", round(s, 4))
    note("x_start", round(s / s0, 2))
    note("iou", at["iou"])
    note("depth_gap", at["gap"])
    note("loss", round(chosen["loss"], 4))
    note("restarts", first[3])
    note("gate", {"passed": chosen["passed"], "chosen": chosen["label"],
                  "candidates": [{"label": c["label"], "frame": int(c["frame"]), "scale": round(c["scale"], 4),
                                  "passed": c["passed"], "checked": c["rows"]} for c in candidates]})
    note("look", looks.look(Z, body, s, pose, camera, frame, folder(), f"{body}_scale", "scale step"))
    return s, {"frame": int(frame), "pose": pose}
