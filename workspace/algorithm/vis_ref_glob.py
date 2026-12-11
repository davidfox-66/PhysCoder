"""Step 4, vis_ref_glob: the poses, scales and camera refined jointly over the observations where bodies are seen, by
differentiable rendering, in Z's frame (the gravity step fixes the world frame later).

1. Initialisation (`prepare`, `parameters`): pose's poses, scale's scales, surfaces' camera; an unposed observation
   takes the nearest posed one (`fill_gaps`), and each (observation, body) cell gets its weight in the loss
   (`cell_weights`). Every body is drawn with the static surfaces (the floor among them) as occluders; the overlap
   term tests the bodies against collision pieces finer than the simulator's (PIECE_THRESHOLD), each object by at
   most OVERLAP_POINTS points on its surface (`overlap_shape`), not its whole drawn mesh, which can have hundreds of
   thousands of vertices and run the GPU out of memory.
2. Loss (`loss_terms`): the model drawn with the parameters (the camera corrected by `camera`), every body drawn
   together, and the terms, each weighted by `WEIGHTS`:
   - "mask", "depth": the pixel loss (`losses.pixel`, its own weights) over the posed cells;
   - "smooth", "rot_smooth": the pose loss with each pose's target the same body's pose at the previous observation
     (`losses.continuity`), the squared step in position and in angle (rad); rot_smooth's weight is set from
     ROT_SMOOTH_DIAL;
   - "overlap": interpenetration (`losses.overlaps`), the squared depth of the deepest point of one object inside
     another, over every pair of a body and another body or a static surface (the ground among them), averaged.
3. Search (`refine`): Adam over the parameters in REFINE: every posed (body, observation) pose, one scale factor per
   body, and one camera correction shared by every observation, a shift, a turn about the camera's centre and a
   focal change, each bounded (`CAMERA_BOUNDS`). Unposed observations are held still by masking their gradients.
   The step with the lowest loss is kept.

The step is `refine(Z, poses, scales, camera, surfaces)`: pose's poses, scale's scales, surfaces' camera and surfaces.
Returns (poses ({body: (T, 7)} position + quaternion (x, y, z, w), world, NaN where unposed), scales ({body: float}),
camera (physcoder.scene.Camera, corrected)); the surfaces are drawn, not refined.

Diagnostics: the IoU and depth error before and after (the feedback table's means over the posed cells); each
weighted term at the start and at the best step (the one that dominates is what the refinement mostly did); the
movement and penetration left; each body's scale factor and IoU; the camera correction; and under "per_frame", each
body's IoU per observation. A scale factor or a camera correction at its bound means the refinement wanted more than
it may take: the start is off.
"""
import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation

from physcoder.evaluate import feedback_table
from physcoder.record import note, step
from physcoder.scene import Camera, SceneModel, Shape
from . import losses

WEIGHTS = {"mask": 1.0, "depth": 1.0, "smooth": 0.125, "rot_smooth": None, "overlap": 5000.0}
"""The terms' weights, with lengths in scene depths (smooth's squared step, the squared overlaps): mask and depth on top
of the pixel loss's own (`losses.WEIGHTS`), 1; smooth lambda_p; overlap lambda_pen; rot_smooth (lambda_q) None is set
from ROT_SMOOTH_DIAL."""

ROT_SMOOTH_DIAL = 0.005
"""rot_smooth's weight, as a fraction of the mask term's size at the start."""

PIECE_THRESHOLD = 0.05
"""CoACD's concavity threshold for the collision pieces the overlap term tests (`Z.shapes`): smaller is finer, closer
to the mesh. None uses the simulator's collision_threshold."""

OVERLAP_POINTS = 2000
"""The most points of an object's surface the overlap term tests (`overlap_shape`): its mesh's convex hull's vertices
(the extremes, where it first reaches into another object), then points spread evenly over its area. The term's
memory grows with points x observations x the other object's collision faces. None tests every vertex of the drawn
mesh."""

MIN_DEPTH_CONFIDENCE = None
"""Observed depth whose point-map confidence (Z.points_conf) is below this is left out of the depth term; None keeps
all of it."""

CAMERA_BOUNDS = {"shift": 0.01, "turn": 0.04, "log_focal": float(np.log(1.15))}
"""The most the camera correction may take: shift (scene depths), turn about the camera's centre (rad), log focal
length."""

REFINE = ("position", "quaternion", "log_scale", "camera")
"""The parameters Adam moves (`parameters`); the others stay at their starting values."""

LR = {"position": 2e-4, "quaternion": 1e-3, "log_scale": 1e-3, "camera": 1e-3}
"""Adam's step per parameter (positions in scene depths)."""

STEPS, STALL = 500, 100
"""The most steps, and the steps without improvement after which it stops."""


# 1. Initialisation

def fill_gaps(P):
    """(T, 7) poses with each unposed observation at the nearest posed one, so the body is still drawn there and can
    hide the others."""
    have = np.flatnonzero(~np.isnan(P).any(1))
    if not len(have):
        raise ValueError("a body has no pose from pose: nothing to refine it from")
    return P[have[np.abs(np.arange(len(P))[:, None] - have[None]).argmin(1)]]


def cell_weights(Z, poses):
    """(T, B) each (observation, body) cell's weight in the pixel loss: 1 where the body is posed, else 0."""
    return np.stack([~np.isnan(poses[b]).any(1) for b in Z.bodies], 1).astype(np.float32)


def overlap_shape(shape, points=OVERLAP_POINTS):
    """The shape as the overlap term tests it: its collision pieces, and as its points (the term reads only a mesh's
    vertices) at most `points` of its surface: its mesh's convex hull's vertices, then area-uniform samples (seeded)
    up to `points`. A mesh with no more vertices than that, or None, is kept whole."""
    vertices, faces = shape.visual
    if points is None or len(vertices) <= points or not len(faces):
        return shape
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    hull = np.asarray(mesh.convex_hull.vertices)
    if len(hull) >= points:
        chosen = hull[np.linspace(0, len(hull) - 1, points).astype(int)]
    else:
        chosen = np.concatenate([hull, np.asarray(trimesh.sample.sample_surface(mesh, points - len(hull), seed=0)[0])])
    return Shape(shape.label, (chosen, np.zeros((0, 3), dtype=np.int64)), shape.collision, shape.static)


def prepare(Z, poses, scales, camera, surfaces):
    """What the refinement draws with and compares against: the model (every body at its filled poses, and the
    static surfaces), the shapes the overlap term tests, the observations, which (observation, body) cells are
    posed, and the cells' weights."""
    shapes = Z.shapes(PIECE_THRESHOLD) + list(surfaces)
    filled = {b: fill_gaps(np.asarray(poses[b], dtype=np.float64)) for b in Z.bodies}
    model = SceneModel(shapes, scales, camera, poses=filled)
    return {"model": model, "shapes": [overlap_shape(s) for s in shapes],
            "obs": Z.observe(Z.bodies, camera, MIN_DEPTH_CONFIDENCE),
            "posed": np.stack([~np.isnan(poses[b]).any(1) for b in Z.bodies], 1),
            "weights": torch.tensor(cell_weights(Z, poses), device="cuda")}


def parameters(prep):
    """The parameters at their starting values: positions (T, B, 3) and quaternions (T, B, 4), world, a log
    scale factor per body (B,), and the camera correction (7,): shift (3), turn (3) and log focal (1), each before its
    bound (`camera`)."""
    gpu = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device="cuda")
    p = prep["model"].params
    return {"position": gpu(p["position"]), "quaternion": gpu(p["quaternion"]),
            "log_scale": gpu(np.zeros(len(p["scale"]))), "camera": gpu(np.zeros(7))}


# 2. Loss

def camera(prep, delta):
    """(intrinsics (T, 3, 3), extrinsics (T, 4, 4)): surfaces' camera corrected by `delta` (7,), each part bounded
    through tanh by CAMERA_BOUNDS: a shift, a turn about the camera's centre, and a focal change."""
    p = prep["model"].params
    K0 = torch.tensor(p["K"], dtype=torch.float32, device="cuda")
    E0 = torch.tensor(p["E"], dtype=torch.float32, device="cuda")
    bounded = torch.tanh(delta)
    focal = torch.exp(bounded[6] * CAMERA_BOUNDS["log_focal"])
    K = K0 * (1 + (focal - 1) * torch.diag(torch.tensor([1.0, 1.0, 0.0], device="cuda")))
    shift = torch.eye(4, device="cuda").repeat(len(E0), 1, 1)
    shift[:, :3, 3] = bounded[:3] * CAMERA_BOUNDS["shift"]
    w = bounded[3:6] * CAMERA_BOUNDS["turn"]
    zero = torch.zeros((), device="cuda")
    turn = torch.eye(4, device="cuda")
    turn[:3, :3] = torch.linalg.matrix_exp(torch.stack([torch.stack([zero, -w[2], w[1]]),
                                                        torch.stack([w[2], zero, -w[0]]),
                                                        torch.stack([-w[1], w[0], zero])]))
    return K, turn @ E0 @ shift


def override(prep, params):
    """The model's parameters as `params` set them: poses, scales and the corrected camera."""
    K, E = camera(prep, params["camera"])
    scale = torch.tensor(prep["model"].params["scale"], dtype=torch.float32, device="cuda")
    return {"position": params["position"], "quaternion": params["quaternion"],
            "scale": scale * torch.exp(params["log_scale"]), "K": K, "E": E}


def loss_terms(prep, params):
    """(the unweighted terms, the measured quantities) of the parameters (`parameters`): the model drawn with them,
    and the terms of the module docstring."""
    given = override(prep, params)
    pred = prep["model"](**given)
    mask, depth = losses.pixel(pred, prep["obs"], prep["weights"], split=True)
    q = pred["q"]
    B = q.shape[1]
    overlap = losses.overlaps(prep["shapes"], given["scale"], q)                    # body pairs, then body-surface
    pairs, surfaces = overlap[:, :B * (B - 1) // 2], overlap[:, B * (B - 1) // 2:]
    smooth, rot_smooth = losses.continuity(q)
    mean_square = lambda a: a.pow(2).mean() if a.numel() else torch.zeros((), device="cuda")
    terms = {"mask": mask, "depth": depth, "smooth": smooth, "rot_smooth": rot_smooth, "overlap": mean_square(overlap)}
    with torch.no_grad():
        dot = (q[:-1, :, 3:] * q[1:, :, 3:]).sum(-1).abs().clamp(max=1)
        measured = {"step_m": float((q[1:, :, :3] - q[:-1, :, :3]).norm(dim=-1).mean()),
                    "turn_deg": float(torch.rad2deg(2 * torch.acos(dot)).mean()),
                    "overlap_m": float(pairs.max()) if pairs.numel() else 0.0,
                    "surface_overlap_m": float(surfaces.max()) if surfaces.numel() else 0.0}
    return terms, measured


# 3. Search

@step
def refine(Z, poses, scales, camera_in, surfaces):
    """(poses, scales, camera), refined jointly: Adam on `loss_terms` from `parameters`, keeping the step with the
    lowest loss.

    poses: pose's {body: (T, 7)}, world; scales: scale's; camera_in and surfaces: surfaces'.
    """
    prep = prepare(Z, poses, scales, camera_in, surfaces)
    params = parameters(prep)
    posed = torch.tensor(prep["posed"], dtype=torch.float32, device="cuda")[..., None]    # unposed: held still
    for name in REFINE:
        params[name].requires_grad_(True)
        if name in ("position", "quaternion"):
            params[name].register_hook(lambda grad: grad * posed)

    with torch.no_grad():
        start = loss_terms(prep, params)
    weights = dict(WEIGHTS)
    if weights["rot_smooth"] is None:
        weights["rot_smooth"] = ROT_SMOOTH_DIAL * abs(float(start[0]["mask"])) / max(float(start[0]["rot_smooth"]), 1e-8)
    opt = torch.optim.Adam([{"params": [params[name]], "lr": LR[name]} for name in REFINE])
    best_loss, best, stalled, step = float("inf"), params, 0, 0
    for step in range(STEPS):
        opt.zero_grad(set_to_none=True)
        total = sum(weights[k] * v for k, v in loss_terms(prep, params)[0].items())
        if total.item() < best_loss - 1e-8:
            best_loss, best, stalled = total.item(), {k: v.detach().clone() for k, v in params.items()}, 0
        else:
            stalled += 1
            if stalled >= STALL:
                break
        total.backward()
        opt.step()
    with torch.no_grad():
        end = loss_terms(prep, best)
        given = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in override(prep, best).items()}
    given["quaternion"] /= np.linalg.norm(given["quaternion"], axis=-1, keepdims=True)
    out = np.where(prep["posed"][..., None], np.concatenate([given["position"], given["quaternion"]], -1), np.nan)
    bodies = list(Z.bodies)
    for key, value in _record(prep, weights, start, end, parameters(prep), best, given,
                              {"run": step + 1, "stopped_early": stalled >= STALL}).items():
        note(key, value)
    return ({b: out[:, i] for i, b in enumerate(bodies)}, {b: float(given["scale"][i]) for i, b in enumerate(bodies)},
            Camera(given["K"], given["E"], Z.height, Z.width))


def _record(prep, weights, start, end, first, best, given, steps):
    """The diagnostics: IoU and depth error, the weighted terms and the measured quantities at the start and at the
    best step, each body's scale factor and IoU, the camera correction, and each body's IoU per observation."""
    bodies = prep["model"].labels
    tables = [feedback_table(prep["model"], prep["obs"], **{k: v.detach() for k, v in override(prep, p).items()})
              for p in (first, best)]
    posed = prep["posed"].reshape(-1)
    mean = lambda a: round(float(np.nanmean(a)), 4) if np.isfinite(a).any() else None
    iou = [t["iou"].to_numpy()[posed] for t in tables]
    depth = [t["depth_abs_err"].to_numpy()[posed] for t in tables]
    after = tables[1].assign(posed=posed)
    E0 = prep["model"].params["E"][0]
    correction = given["E"][0] @ np.linalg.inv(E0)
    factor = np.exp(best["log_scale"].cpu().numpy())
    return {
        "iou": {"before": mean(iou[0]), "after": mean(iou[1])},
        "depth_cm": {"before": mean(100 * depth[0]), "after": mean(100 * depth[1])},
        "terms": {"start": {k: round(float(weights[k] * v), 5) for k, v in start[0].items()},
                  "best": {k: round(float(weights[k] * v), 5) for k, v in end[0].items()}},
        "measured": {"start": {k: round(v, 4) for k, v in start[1].items()},
                     "best": {k: round(v, 4) for k, v in end[1].items()}},
        "scale_factor": {b: round(float(factor[i]), 4) for i, b in enumerate(bodies)},
        "body_iou": {b: mean(after[(after.body == b) & after.posed]["iou"].to_numpy()) for b in bodies},
        "camera_correction": {"shift_m": round(float(np.linalg.norm(correction[:3, 3])), 4),
                              "turn_deg": round(float(np.degrees(Rotation.from_matrix(correction[:3, :3]).magnitude())), 3),
                              "focal": round(float(given["K"][0, 0, 0] / prep["model"].params["K"][0, 0, 0]), 4)},
        "steps": steps,
        "weights": {k: round(v, 6) for k, v in weights.items()},
        "per_frame": {b: {int(r.observation): round(float(r.iou), 4) for r in after[(after.body == b) & after.posed]
                          .itertuples() if np.isfinite(r.iou)} for b in bodies},
    }
