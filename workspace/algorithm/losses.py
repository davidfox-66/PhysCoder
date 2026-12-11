"""The loss terms the steps build their objectives from: the pixel loss against the masks and depth, pose continuity, the
distance to target poses, and how deep objects overlap. Plain helpers, no steps. A step writes any other term it needs
itself.

    pred = model(position=pos, quaternion=quat)        # pos, quat torch tensors requiring gradients
    obs = Z.observe(model.labels, model.camera)
    loss = pixel(pred, obs) + 0.1 * sum(continuity(pred["q"])) + overlaps(shapes, scale, pred["q"]).pow(2).mean()

Every term takes numpy arrays or torch tensors, returns torch tensors on the GPU, and keeps gradients when its inputs
have them. Every term keeps a leading axis of candidates: given P candidates' predictions, it returns P values.
"""
from __future__ import annotations

import numpy as np
import torch

from physcoder.engine.geometry import overlaps as overlap_depth

WEIGHTS = {"mask": 1.0, "depth": 50.0}
"""The pixel loss's weights, lambda_m and lambda_d: the mask term 1, the depth term 50 per unit of length of depth
error (scene depths before the world is rescaled). Raise the depth weight when bodies sit at the right place in the
image but the wrong distance; lower it when noisy depth pulls them off their masks. A step can pass its own
(`pixel`'s `depth_weight`)."""


OCCLUSION_MARGIN = 0.02
"""epsilon: how much nearer than a drawn object an occluder must be seen to count as hiding it, in the world's length
unit: room for depth noise. Raise it when objects behind a body are taken as hiding it; lower it when objects in front
of a body are drawn over."""


def hidden(pred, obs):
    """(..., T, h, w) the pixels O the mask term leaves out: where an occluder (`Z.observe`'s "occluders", an object seen
    but not drawn) is seen nearer than the object is drawn there, by more than OCCLUSION_MARGIN, in the edge-filled depth
    ("filled"). An occluder seen behind the drawing hides nothing: drawing over it counts as drawing where nothing is
    seen."""
    seen, drawn = obs["filled"], pred["depth"]
    return obs["occluders"] * ((drawn > 0) & (seen > 0) & (seen < drawn - OCCLUSION_MARGIN))


def pixel(pred, obs, weights=None, split: bool = False, depth_weight=None):
    """(...) Diff-DOPE's pixel loss (Tremblay et al. 2023) of a model's prediction against the observations.

    Per (observation, object) cell, summed over its pixels:
    - mask: |drawn coverage - observed mask|, left out where an object not drawn is seen nearer (`hidden`);
    - depth: |drawn depth - observed depth| inside the observed mask, where the observed depth is known. Where the
      object covers the pixel (coverage above 0.5) the drawn depth is the depth drawn there; elsewhere it is the depth
      of the object's origin, so mask pixels the silhouette misses still pull the object towards the surface seen.
    Each cell's terms are divided by its own observed mask area (a cell where the object isn't seen, by the mean area of
    the cells where it is), so every object and observation counts alike, and the loss is WEIGHTS["mask"] x mask +
    WEIGHTS["depth"] x depth (or `depth_weight`), averaged over the cells with their weights: a loss per pixel of mask,
    comparable across videos and resolutions.

    pred: the model's output, with masks (..., T, B, h, w), depth (..., T, h, w) and origin (..., T, B). obs:
    `Z.observe` of the same objects through the same camera, (T, B, ...); a step that draws each candidate at its
    own observation indexes obs by those observations so it broadcasts against pred. weights: (T, B), or
    broadcastable to (..., T, B), each cell's weight (default 1; 0 leaves a cell out). split: return (mask, depth),
    each weighted, instead of their sum.
    """
    coverage, targets = pred["masks"], obs["masks"]
    kept = 1 - hidden(pred, obs)[..., None, :, :]
    observed = obs["depth"][..., None, :, :]
    mask = ((coverage - targets).abs() * kept).sum((-2, -1))                             # (..., T, B)
    drawn = torch.where(coverage > 0.5, pred["depth"][..., None, :, :], pred["origin"][..., None, None])
    valid = torch.isfinite(observed) & (observed > 0)
    depth = ((drawn - torch.nan_to_num(observed, nan=0.0)).abs() * targets * valid).sum((-2, -1))
    w = torch.ones_like(obs["area"]) if weights is None else _torch(weights)
    w = torch.broadcast_to(w, torch.broadcast_shapes(w.shape, mask.shape))
    area = obs["area"]
    mean_area = ((area * (w > 0)).sum((-2, -1)) / ((w > 0) & (area > 0)).sum((-2, -1)).clamp(min=1)).clamp(min=1)
    own = torch.where(area > 0, area, mean_area[..., None, None])                       # each cell's normaliser
    per = lambda term: (term / own * w).sum((-2, -1)) / w.sum((-2, -1)).clamp(min=1e-12)
    lam = WEIGHTS["depth"] if depth_weight is None else depth_weight
    mask, depth = WEIGHTS["mask"] * per(mask), lam * per(depth)
    return (mask, depth) if split else mask + depth


def continuity(q):
    """(position (...), angle (...)): the squared step between consecutive observations, in position (m^2) and in
    angle (rad^2), each a mean over the steps and objects. q (..., T, B, 7)."""
    q = _torch(q)
    return (((q[..., 1:, :, :3] - q[..., :-1, :, :3]) ** 2).sum(-1).mean((-2, -1)),
            _angle(q[..., :-1, :, 3:], q[..., 1:, :, 3:]).pow(2).mean((-2, -1)))


def pose_distance(q, target, length: float = 1.0, rot_weight=1.0):
    """(...) poses against target poses: the mean over the targeted (observation, object) pairs of
    (|position gap| / length)^2 + (rot_weight x angle between the orientations)^2.

    q (..., T, B, 7); target (T, B, 7), NaN where an object has no target at an observation; length, a number or
    (B,), sets how far counts as much as one radian (each body's size, for errors in sizes); rot_weight: a number or (B,), 0 to leave an object's orientation out (a ball
    whose spin can't be seen).
    """
    q, target = _torch(q), _torch(target)
    posed = torch.isfinite(target).all(-1)                                               # (T, B)
    target = torch.where(posed[..., None], target, torch.zeros_like(target))
    dp = ((q[..., :3] - target[..., :3]) ** 2).sum(-1) / _torch(length) ** 2
    angle = _angle(q[..., 3:], target[..., 3:] + ~posed[..., None]) * _torch(rot_weight)
    return ((dp + angle ** 2) * posed).sum((-2, -1)) / posed.sum().clamp(min=1)


def overlaps(shapes, scale, q):
    """(..., T, pairs) how deep (m) each pair of objects overlaps at each observation, 0 where they don't: every two
    dynamic objects (0 with 1, 0 with 2, ..., 1 with 2, ...), then each dynamic object with each static one (the
    floor among them), in the order of `shapes`. Square it and take its mean for a loss.

    A pair's overlap is the depth of the deepest vertex of either object's triangle mesh, the one that is drawn,
    inside the other's collision pieces: an exact sphere, box or cylinder is taken as a polytope close to it, and a
    plane, the floor's, as everything below it. Shapes with finer pieces (`Z.shapes(threshold)`) follow their meshes
    more closely. The shapes passed needn't be the model's: a step can keep bodies out of the floor without drawing
    it.

    shapes: the objects, dynamic and static; the dynamic ones, in order, are q's B. scale: {label: float}, or (B,)
    or (..., B) for the dynamic objects. q (..., T, B, 7).
    """
    dynamic = [s for s in shapes if not s.static]
    return overlap_depth(dynamic, _scales(scale, dynamic), q, [s for s in shapes if s.static])


def _scales(scale, dynamic):
    """Scales as {label: float}, or as an array or tensor already in the dynamic objects' order."""
    return np.array([float(scale[s.label]) for s in dynamic]) if isinstance(scale, dict) else scale


def _angle(a, b):
    """The angle (rad) of the rotation between orientations a and b (..., 4), quaternions (x, y, z, w) of any
    length: 2 atan2(|vector part|, |scalar part|) of the rotation from a to b, exact and with finite gradients at 0."""
    a, b = torch.broadcast_tensors(torch.nn.functional.normalize(a, dim=-1), torch.nn.functional.normalize(b, dim=-1))
    w = (a * b).sum(-1)
    v = a[..., 3:] * b[..., :3] - b[..., 3:] * a[..., :3] - torch.cross(a[..., :3], b[..., :3], dim=-1)
    return 2 * torch.atan2(torch.linalg.vector_norm(v, dim=-1), w.abs())


def _torch(a):
    """`a` as a float32 tensor on the GPU, keeping its gradients if it is a tensor already."""
    if torch.is_tensor(a):
        return a.to(device="cuda", dtype=torch.float32)
    return torch.tensor(np.asarray(a, dtype=np.float64), dtype=torch.float32, device="cuda")
