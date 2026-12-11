"""Step 3, pose: each body's pose at every observation where it is seen, tracked outward from its anchor.

Each body is tracked on its own, its scale fixed, from its anchor (scale's pose at one observation) outward in both
directions, one observation at a time, by CMA-ES over position and rotation.

1. Initialisation: the anchor, from scale; whether the body is static (Z's role, checked against how far its points
   move: `static_spread`); and, for each observation, the start (`predict`): the pose the ones before it
   predict (constant velocity); that prediction moved onto the median of the observation's masked points (catches a
   body that moved far, if the depth is right there); or the prediction moved across the image by as far as the mask's
   centroid moved since the previous observation, at the prediction's distance (no depth needed); whichever scores best.
2. Loss (`loss`): the pixel loss (`losses.pixel`) of the body drawn alone in its window, as in scale, plus
   rotation continuity: `turn_prior` times the squared angle turned from the previous observation's pose, and
   translation continuity: `move_prior` times the squared step from its position, in the body's sizes. Of the
   orientations the image can't tell apart (a cube's faces, a cylinder's spin), the nearest wins.
3. Search (`follow`): both directions at once, their candidates drawn in one call per generation, each at its own
   observation. Observations where the mask has fewer than MIN_MASK_PX pixels are skipped and stay unposed: filling
   them is extrapolate's job. Poses are body-to-camera while tracking (the camera placed at the world's origin,
   `at_origin`); the track is then moved into surfaces' camera's frame (Z's), and a static body gets one
   pose for the clip (`hold_still`).

The step, one call per body: `track(Z, body, scale, anchor, camera, seed, population, generations, turn_prior, steps,
bounds, move_prior)`, with scale's scale and anchor for the body and surfaces' camera; the settings default to the constants below.
Returns the body's poses ((T, 7): position + quaternion (x, y, z, w), world, NaN where unposed).

Diagnostics: "static_spread" (a static body only), how far its points move, over its size; "posed" and "seen", the
observations posed and seen; "iou" (mean) and "worst"; "turn_max", the largest turn between observations;
"per_frame", each posed observation's IoU, depth error, loss, turn and start. Low IoU from one observation on, after a
large turn, is a track that flipped: a larger `turn_prior`, or more generations, may hold it. "flagged": the runs of
observations whose visible IoU is below `looks.FLAG` x the anchor's, and "looks": for the first and the worst of each run
(at most `looks.MAX_LOOKS`), the paths of three images of the body there (`looks`), to open with the Read tool. Look at
every flagged one: a track can settle in a bad local optimum (flipped, left behind by a fast move, pulled onto a
neighbour) and stay there. If it has, track that stretch again another way: from another anchor, with another
`turn_prior` or more generations, or from a start of your own.
"""
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from physcoder.evaluate import feedback_table
from physcoder.record import folder, note, step
from physcoder.scene import Camera, SceneModel
from . import looks, losses

TURN_PRIOR = 0.1
"""Weight of the squared angle (rad) turned from the previous observation's pose, against the pixel loss: `track`'s
default."""

MOVE_PRIOR = 1.0
"""Weight of the squared step (in the body's sizes) from the previous observation's position, against the pixel loss:
`track`'s default. Raise it when a track drifts or jitters where the image says little (along the camera's rays, for a
small body); lower it when a fast body lags behind its mask."""

MIN_MASK_PX = 200
"""An observation whose mask has fewer pixels than this is skipped."""

STEPS = {"position": 0.05, "rotation": 0.1}
"""CMA-ES's unit step per coordinate: position as a fraction of the body's size, rotation (rad)."""

BOUNDS = {"position": 1.0, "rotation": np.pi}
"""How far an observation's search may go from its start: position as a fraction of the body's size, rotation."""

POPULATION, GENERATIONS, SEED = 64, 30, 0
"""CMA-ES's population and most generations per observation, and its seed: `track`'s defaults."""

PATIENCE = (8, 1e-3)
"""An observation's search stops after this many generations without improving its best loss by this fraction."""

WINDOW_MARGIN = (0.5, 16)
"""Each body is drawn only in a window around it (`Z.window`): its largest mask box over the clip, grown by this
fraction of its size, plus these pixels, on each side."""


# 1. Initialisation

def shape_of(Z, body):
    return next(s for s in Z.shapes() if s.label == body)


def size_of(shape, scale):
    """The body's longest side at this scale, in the world's unit."""
    vertices = shape.visual[0]
    return scale * float(np.max(vertices.max(0) - vertices.min(0)))


def static_spread(Z, body, size):
    """How far the median of the body's masked points (world_raw) moves over the observations: the 90th percentile
    distance from their median, over `size`. None with fewer than two observations to compare."""
    medians = []
    for f, mask in enumerate(np.asarray(Z.masks(body))):
        if mask.sum() >= MIN_MASK_PX:
            points = np.asarray(Z.points[f][mask], dtype=np.float64)
            points = points[np.isfinite(points).all(1)]
            if len(points) >= 10:
                medians.append(np.median(points, axis=0))
    if len(medians) < 2:
        return None
    medians = np.stack(medians)
    distance = np.linalg.norm(medians - np.median(medians, axis=0), axis=1)
    return round(float(np.percentile(distance, 90) / size), 3)


def predict(poses, history, f):
    """The start for observation f from those tracked before it, `history` (the latest last): constant velocity."""
    last = poses[history[-1]].copy()
    if len(history) < 2:
        return last
    prev = poses[history[-2]]
    k = (f - history[-1]) / (history[-1] - history[-2])
    turn = Rotation.from_matrix(last[:3, :3] @ prev[:3, :3].T).as_rotvec() * k
    last[:3, :3] = Rotation.from_rotvec(turn).as_matrix() @ last[:3, :3]
    last[:3, 3] = last[:3, 3] + (last[:3, 3] - prev[:3, 3]) * k
    return last


def at_origin(camera):
    """The camera placed at the world's origin (its extrinsics the identity): poses drawn through it are
    body-to-camera."""
    return Camera(camera.intrinsics, np.broadcast_to(np.eye(4), camera.extrinsics.shape), camera.height,
                  camera.width)


# 2. Loss

def loss(model, obs, frames, R, t, previous, turn_prior, prev_t=None, move_prior=0.0, size=1.0):
    """(P,) the pixel loss of P candidates drawn alone with hard coverage, each at its own observation `frames` (P,)
    (rotations R (P, 3, 3), positions t (P, 3), body-to-camera), plus `turn_prior` x the squared angle turned from
    `previous` (P, 3, 3). `model` holds the body at every observation, `obs` its observations. Plus `move_prior` x the squared step from `prev_t` (P, 3), in
    units of `size`."""
    f = np.asarray(frames)
    pred = model(position=t[:, None, None], quaternion=Rotation.from_matrix(R).as_quat()[:, None, None],
                 K=model.params["K"][f][:, None], E=model.params["E"][f][:, None], soft=False)
    index = torch.as_tensor(f, device="cuda")
    own = {k: v[index][:, None] for k, v in obs.items()}                  # each candidate's own observation
    turned = Rotation.from_matrix(np.einsum("pij,pkj->pik", R, previous)).magnitude()
    pixel = losses.pixel(pred, own)
    moved = 0.0 if prev_t is None else (((t - prev_t) / size) ** 2).sum(1)
    return pixel.cpu().numpy().astype(np.float64) + turn_prior * turned ** 2 + move_prior * moved


# 3. Search

def follow(Z, body, scale, anchor, camera, seed, population, generations, turn_prior, steps, bounds,
           move_prior=0.0):
    """Track the body from its anchor, both directions at once (`track`'s settings).

    Returns (poses (T, 4, 4) body-to-camera, NaN where skipped; {observation: {"loss", "turn_deg", "start",
    "generations"}} for each one searched).
    """
    from cmaes import CMA

    f0 = int(anchor["frame"])
    shape = shape_of(Z, body)
    size = size_of(shape, scale)
    corners, window = Z.window([body], WINDOW_MARGIN)
    view = at_origin(camera).cropped(corners, window)
    model = SceneModel([shape], {body: scale}, view, poses={body: np.tile([0, 0, 0, 0, 0, 0, 1.0], (Z.n_obs, 1))})
    obs = Z.observe([body], view, alone=True)
    masks = np.asarray(Z.masks(body))
    evidence = masks.reshape(len(masks), -1).sum(1) >= MIN_MASK_PX
    E = np.asarray(Z.camera.extrinsics)
    poses = np.full((Z.n_obs, 4, 4), np.nan)
    poses[f0] = anchor["pose"]
    queues = [[f for f in range(f0 + 1, Z.n_obs) if evidence[f]], [f for f in range(f0 - 1, -1, -1) if evidence[f]]]
    history = [[f0], [f0]]
    unit = np.array([bounds["position"] / steps["position"]] * 3 + [bounds["rotation"] / steps["rotation"]] * 3)
    box = np.stack([-unit, unit], axis=1)

    def points_centre(f):
        """The median of observation f's masked points, camera frame; None with fewer than 10."""
        points = np.asarray(Z.points[f][masks[f]], dtype=np.float64)
        points = points[np.isfinite(points).all(1)]
        return np.median(points @ E[f][:3, :3].T + E[f][:3, 3], axis=0) if len(points) >= 10 else None

    K = np.asarray(camera.intrinsics, dtype=np.float64)

    def mask_centroid(f):
        ys, xs = np.nonzero(masks[f])
        return np.array([xs.mean(), ys.mean()]) if len(xs) else None

    def decode(X, start):
        R = Rotation.from_rotvec(X[:, 3:6] * steps["rotation"]).as_matrix() @ start[:3, :3]
        return R, start[:3, 3] + X[:, :3] * steps["position"] * size

    scores = lambda frames, R, t, previous, prev_t: loss(model, obs, frames, R, t, previous, turn_prior, prev_t,
                                                         move_prior, size)
    record = {}
    while queues[0] or queues[1]:
        active = [d for d in (0, 1) if queues[d]]
        frame, previous, prev_t, start, opt, best = {}, {}, {}, {}, {}, {}
        for d in active:
            f = frame[d] = queues[d][0]
            previous[d] = poses[history[d][-1]][:3, :3]
            prev_t[d] = poses[history[d][-1]][:3, 3]
            options, names = [predict(poses, history[d], f)], ["prediction"]
            centre = points_centre(f)
            if centre is not None:
                options.append(options[0].copy())
                options[-1][:3, 3] = centre
                names.append("points")
            c_now, c_prev = mask_centroid(f), mask_centroid(history[d][-1])
            if c_now is not None and c_prev is not None:          # the prediction moved as the mask moved, same distance
                o = options[0].copy()
                p = o[:3, 3]
                uv = (K[f] @ p)[:2] / p[2] + (c_now - c_prev)
                o[:3, 3] = p[2] * np.linalg.inv(K[f]) @ np.array([uv[0], uv[1], 1.0])
                options.append(o)
                names.append("centroid")
            L = scores([f] * len(options), np.stack([o[:3, :3] for o in options]),
                       np.stack([o[:3, 3] for o in options]), np.repeat(previous[d][None], len(options), 0),
                       np.repeat(prev_t[d][None], len(options), 0))
            k = int(np.argmin(L))
            start[d] = options[k]
            opt[d] = CMA(mean=np.zeros(6), sigma=1.0, bounds=box, population_size=population, seed=seed)
            best[d] = (float(L[k]), np.zeros(6), names[k])
        running, stale, ran = list(active), {d: 0 for d in active}, {d: 0 for d in active}
        for _ in range(generations):
            X = {d: np.array([opt[d].ask() for _ in range(population)]) for d in running}
            drawn = [decode(X[d], start[d]) for d in running]
            L = scores(np.concatenate([[frame[d]] * population for d in running]),
                       np.concatenate([R for R, _ in drawn]), np.concatenate([t for _, t in drawn]),
                       np.concatenate([np.repeat(previous[d][None], population, 0) for d in running]),
                       np.concatenate([np.repeat(prev_t[d][None], population, 0) for d in running]))
            for n, d in enumerate(running):
                part = L[n * population:(n + 1) * population]
                opt[d].tell(list(zip(X[d], part)))
                k = int(np.argmin(part))
                stale[d] = 0 if part[k] < best[d][0] - PATIENCE[1] * abs(best[d][0]) else stale[d] + 1
                ran[d] += 1
                if part[k] < best[d][0]:
                    best[d] = (float(part[k]), X[d][k].copy(), best[d][2])
            running = [d for d in running if stale[d] < PATIENCE[0]]
            if not running:
                break
        for d in active:
            f = frame[d]
            R, t = decode(best[d][1][None], start[d])
            poses[f] = np.eye(4)
            poses[f][:3, :3], poses[f][:3, 3] = R[0], t[0]
            record[f] = {"loss": round(best[d][0], 4), "start": best[d][2], "generations": ran[d],
                         "turn_deg": round(float(np.degrees(Rotation.from_matrix(R[0] @ previous[d].T).magnitude())), 2)}
            history[d].append(f)
            queues[d].pop(0)
    return poses, record


def hold_still(poses):
    """One world pose for the whole clip, from poses (T, 4, 4): the median position and the chordal-mean rotation over
    the observations that have one (unchanged if none has)."""
    P = poses[~np.isnan(poses).any(axis=(1, 2))]
    if not len(P):
        return poses
    held = np.eye(4)
    held[:3, 3] = np.median(P[:, :3, 3], axis=0)
    u, _, vt = np.linalg.svd(P[:, :3, :3].sum(0))
    held[:3, :3] = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    return np.repeat(held[None], len(poses), 0)


def score(Z, body, scale, poses, camera):
    """The feedback table of the body drawn alone at its posed observations (`poses` (T, 7), world), in its
    window; None if it has none."""
    frames = np.flatnonzero(~np.isnan(poses).any(1))
    if not len(frames):
        return None
    corners, window = Z.window([body], WINDOW_MARGIN)
    view = camera.cropped(corners, window).at(frames)
    model = SceneModel([shape_of(Z, body)], {body: scale}, view, poses={body: poses[frames]})
    return feedback_table(model, Z.observe([body], view, alone=True))


def as_vectors(P):
    """(T, 4, 4) transforms -> (T, 7) position + quaternion (x, y, z, w), NaN rows where a transform is NaN."""
    out = np.full((len(P), 7), np.nan)
    have = ~np.isnan(P).any(axis=(1, 2))
    out[have, :3] = P[have, :3, 3]
    if have.any():
        out[have, 3:] = Rotation.from_matrix(P[have, :3, :3]).as_quat()
    return out


@step
def track(Z, body, scale, anchor, camera, seed=SEED, population=POPULATION, generations=GENERATIONS,
          turn_prior=TURN_PRIOR, steps=STEPS, bounds=BOUNDS, move_prior=MOVE_PRIOR):
    """The body's poses wherever it is seen ((T, 7), world, NaN where unposed), tracked from scale's `anchor` at its
    `scale`, through surfaces' `camera`; one pose for the clip if Z marks it static."""
    tracked, tracked_at = follow(Z, body, scale, anchor, camera, seed, population, generations, turn_prior, steps,
                                 bounds, move_prior)
    world = np.linalg.inv(camera.extrinsics) @ tracked                # body-to-camera -> world
    if Z.body(body).role == "static":
        note("static_spread", static_spread(Z, body, size_of(shape_of(Z, body), scale)))
        world = hold_still(world)
    poses = as_vectors(world)
    table = score(Z, body, scale, poses, camera)
    rows = {} if table is None else {int(r.observation): r for r in table.itertuples()}
    ious = {f: float(r.iou) for f, r in rows.items() if np.isfinite(r.iou)}
    turns = [r["turn_deg"] for r in tracked_at.values()]
    worst = min(ious, key=ious.get) if ious else None
    note("posed", len(rows))
    note("seen", int((np.asarray(Z.mask_area(body)) >= MIN_MASK_PX).sum()))
    note("iou", round(float(np.mean(list(ious.values()))), 3) if ious else None)
    note("worst", [worst, round(ious[worst], 4)] if ious else None)
    note("turn_max", round(max(turns), 1) if turns else None)
    note("per_frame", {f: {"iou": round(float(r.iou), 4), "depth_cm": round(100 * float(r.depth_abs_err), 2),
                           **tracked_at.get(f, {})} for f, r in rows.items()})
    seen_as = camera.extrinsics @ np.where(np.isnan(world), np.nan, world)        # body-to-camera, as drawn for a look
    visible = looks.per_frame(Z, body, scale, seen_as, camera, MIN_MASK_PX)
    f0 = int(anchor["frame"])
    reference = visible.get(f0, max(visible.values()) if visible else None)
    if reference is not None:
        show, runs = looks.flagged(visible, reference)
        note("flagged", runs)
        note("looks", [looks.look(Z, body, scale, seen_as[f], camera, f, folder(), f"{body}_obs{f:03d}", "pose step",
                                  reference=reference) for f in show])
    return poses
