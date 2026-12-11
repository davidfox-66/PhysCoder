"""The scene's scale from free flight, measured in the masks. EDITABLE. Plain helpers, no steps (gravity.direction calls
`scale`).

A body in free flight accelerates straight down at GRAVITY (9.81 m/s^2). Its fall shows in the image: with the body's
size known (in Z's units, from the scale and pose steps), only one distance makes the drawn fall match the masks, so
fitting the fall to the masks measures gravity in Z's units, and GRAVITY over it is the factor that turns Z's world into
metres. The approach is similar to GraviCap's (Dabral et al., ICCV 2021: a projectile fitted to the object's 2D track by
reprojection error, gravity's strength known), with the body drawn at its size and scored on its mask in place of a
tracked point. Depth is not used: on an estimated Z it is too noisy to differentiate twice.

1. Free-fall segments (`segments`): runs of at least N_FALL observations where a moving body is posed and farther than
   GAMMA of its size from every other object and the ground (gravity.clearances), cut where its mask's centre in the
   image reverses with a jump of more than JUMP_PX per video frame (a bounce or a catch), or moves less than REST_PX per
   video frame (at rest).
2. Fitting (`fit`), each fit by CMA-ES over the body centre's start position, start velocity and acceleration (world,
   Z's units), the body drawn at those positions with the orientations posing gave and scored by the mask term alone:
   first with the acceleration free, as a test, kept only if it points within THETA_MAX_DEG of `down` (motion driven by
   more than gravity, such as sliding down a slope, points elsewhere); then, for a kept segment, with the acceleration
   held along `down`, which gives gravity's strength g. The segment is accepted if the fall along `down` fits the masks
   within ETA_FIT of the free fit's loss.
3. Scale conversion: GRAVITY over the median g of the accepted segments; None when none is accepted.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from physcoder.scene import SceneModel

from .pose import WINDOW_MARGIN, at_origin, shape_of, size_of
from . import losses

GRAVITY = 9.81
"""m/s^2, the simulator's."""
N_FALL = 5
"""N_fall: the shortest free-fall segment, in observations."""
GAMMA = 0.05
"""gamma: a body is clear when every other object and the ground are farther than this share of its size."""
JUMP_PX, REST_PX = 10.0, 1.0
"""Image-velocity break (a reversal by more than this is a bounce or a catch) and rest threshold, in pixels per video
frame."""
ETA_FIT = 0.02
"""eta_fit: a segment is accepted if the fall along `down` fits the masks within this of the free fit (mask loss)."""
THETA_MAX_DEG = 30.0
"""theta_max (`max_tilt_deg`'s default): a segment is kept only if its free fit's acceleration is within this angle
(degrees) of `down`. It rejects sliding and sideways motion; its weak point is short real falls on noisy tracks, whose
fitted direction is unreliable and can land outside it. Lower it when sideways motion counts as falls; raise it when real
falls are missed."""
POPULATION, GENERATIONS, SEED = 64, 120, 0
"""CMA-ES."""


def segments(Z, body, clear, posed):
    """Free-fall segments of one body: arrays of observation indices (module docstring, 1)."""
    t = np.asarray(Z.observation_times, dtype=np.float64)
    per_obs = max(1, int(round((t[1] - t[0]) * Z.fps))) if len(t) > 1 else 1        # video frames per observation
    masks = np.asarray(Z.masks(body))
    runs, start = [], None
    for i, ok in enumerate(list(clear & posed) + [False]):
        if ok and start is None:
            start = i
        if not ok and start is not None:
            if i - start >= N_FALL:
                runs.append(np.arange(start, i))
            start = None
    out = []
    for run in runs:
        c = np.array([np.argwhere(masks[f]).mean(0)[::-1] if masks[f].any() else (np.nan, np.nan) for f in run])
        v = np.diff(c, axis=0)
        breaks = {i for i in range(1, len(v)) if np.isnan(v[i]).any() or np.isnan(v[i - 1]).any()
                  or (v[i] @ v[i - 1] < 0 and np.linalg.norm(v[i] - v[i - 1]) > JUMP_PX * per_obs)}
        moving = [not np.isnan(x).any() and np.linalg.norm(x) >= REST_PX * per_obs for x in v] + [True]
        piece = []
        for i, f in enumerate(run):
            if i in breaks or not moving[i]:
                if len(piece) >= N_FALL:
                    out.append(np.array(piece))
                piece = [f] if moving[i] else []
            else:
                piece.append(f)
        if len(piece) >= N_FALL:
            out.append(np.array(piece))
    return out


def fit(Z, body, frames, scale, poses, camera, down, max_tilt_deg=THETA_MAX_DEG):
    """One segment fitted (module docstring, 2): {"tilt_deg": the free fit's acceleration from down, "loss_free", and,
    if the tilt test passes, "g": gravity in Z's units along down and "loss_down" (else None for both)}."""
    from cmaes import CMA
    times = np.asarray(Z.observation_times, dtype=np.float64)
    tau = times[frames] - times[frames[0]]
    P = np.asarray(poses[body], dtype=np.float64)[frames]
    A = np.stack([np.ones_like(tau), tau, tau ** 2 / 2], 1)
    init = np.linalg.lstsq(A, P[:, :3], rcond=None)[0]                      # the posed positions' parabola: the start
    shape = shape_of(Z, body)
    size = size_of(shape, scale)
    corners, window = Z.window([body], WINDOW_MARGIN)
    view = at_origin(camera).at(frames).cropped(corners[frames], window)
    model = SceneModel([shape], {body: scale}, view, poses={body: np.tile([0, 0, 0, 0, 0, 0, 1.0], (len(frames), 1))})
    obs = Z.observe([body], view, alone=True)
    E = np.asarray(camera.extrinsics)[frames]
    q = Rotation.from_matrix(np.einsum("fij,fjk->fik", E[:, :3, :3], Rotation.from_quat(P[:, 3:]).as_matrix())).as_quat()
    T = max(float(tau[-1]), 1e-3)
    down = np.asarray(down, dtype=np.float64) / np.linalg.norm(down)
    g0 = max(abs(float(init[2] @ down)), 1e-3)

    def loss(paths):
        cam = np.einsum("fij,pfj->pfi", E[:, :3, :3], paths) + E[None, :, :3, 3]
        pred = model(position=cam[:, :, None], quaternion=np.broadcast_to(q[None, :, None], (len(paths), len(frames), 1, 4)),
                     soft=False)
        return losses.pixel(pred, obs, split=True)[0].cpu().numpy().astype(np.float64)

    def path(c0, v0, a):
        return c0 + v0 * tau[:, None] + 0.5 * a * tau[:, None] ** 2

    def search(n, decode):
        opt = CMA(mean=np.zeros(n), sigma=0.3, population_size=POPULATION, seed=SEED)
        best = (float(loss(np.stack([path(*decode(np.zeros(n)))]))[0]), np.zeros(n))
        for _ in range(GENERATIONS):
            X = np.array([opt.ask() for _ in range(POPULATION)])
            L = loss(np.stack([path(*decode(x)) for x in X]))
            opt.tell(list(zip(X, L)))
            k = int(np.argmin(L))
            if L[k] < best[0]:
                best = (float(L[k]), X[k].copy())
        return best

    pos, vel = np.array([size] * 3), np.array([size / T] * 3)
    along = lambda x: (init[0] + x[:3] * pos, init[1] + x[3:6] * vel, g0 * np.exp(x[6]) * down)
    free = lambda x: (init[0] + x[:3] * pos, init[1] + x[3:6] * vel, init[2] + x[6:9] * size / T ** 2)
    f_loss, f_x = search(9, free)
    a = free(f_x)[2]
    tilt = float(np.degrees(np.arccos(np.clip(a @ down / (np.linalg.norm(a) + 1e-12), -1, 1))))
    out = {"tilt_deg": round(tilt, 1), "loss_free": round(f_loss, 4), "g": None, "loss_down": None,
           "size": round(float(size), 4)}
    if tilt <= max_tilt_deg:
        d_loss, d_x = search(7, along)
        out.update(g=float(g0 * np.exp(d_x[6])), loss_down=round(d_loss, 4))
    return out


def scale(Z, shapes, scales, poses, camera, near, down, max_tilt_deg=THETA_MAX_DEG):
    """(the factor that turns Z's world into metres, or None; the report per candidate segment). `near`:
    gravity.clearances' distances; `poses`: vis_ref_glob's (world, NaN where unposed); `down`: world, unit."""
    found, report = [], {}
    for s in shapes:
        if s.static or Z.body(s.label).role == "static":
            continue
        posed = ~np.isnan(np.asarray(poses[s.label], dtype=np.float64)).any(1)
        gap = GAMMA * size_of(shape_of(Z, s.label), scales[s.label])
        for frames in segments(Z, s.label, np.asarray(near[s.label]) > gap, posed):
            r = fit(Z, s.label, frames, scales[s.label], poses, camera, down, max_tilt_deg)
            counts = r["g"] is not None and r["loss_down"] <= r["loss_free"] + ETA_FIT
            r.update(observations=[int(frames[0]), int(frames[-1])],
                     scale=None if r["g"] is None else round(GRAVITY / r["g"], 4), counts=counts)
            report.setdefault(s.label, []).append(r)
            if counts:
                found.append(GRAVITY / r["g"])
    return (float(np.median(found)) if found else None), report
