"""Geometry at poses: how deep objects overlap, and how high their collision pieces' lowest points are.

An overlap tests one object's triangle mesh, the one that is drawn, against the other's collision pieces. Every piece
is treated as a convex polytope, its faces as planes n . x <= d (outward unit normals): a hull is its own polytope;
an exact sphere, box or cylinder is approximated by one (an icosphere, the box, a 16-sided prism); a plane is the one
face z <= 0, everything below it solid. Lowest points are exact for primitives. Scales are isotropic, so an object at
scale s has its vertices and its plane offsets times s.
"""
from __future__ import annotations

import weakref

import numpy as np
import torch
import trimesh

PRISM_SIDES = 16
"""The sides of the prism that stands in for a cylinder when measuring overlaps."""

_PLANES = weakref.WeakKeyDictionary()                  # Shape -> its pieces' face planes on the GPU, computed once
_VERTICES = weakref.WeakKeyDictionary()                # Shape -> its triangle mesh's vertices on the GPU


def planes(shape) -> torch.Tensor:
    """(K, P, 4) the face planes of each of a shape's collision pieces, in its own frame, padded with planes that are
    never the most violated. Cached per shape."""
    if shape not in _PLANES:
        out = []
        for piece in shape.collision:
            if piece.kind == "plane":
                out.append(np.asarray(piece.points, dtype=np.float64)[None])     # n . x <= c
                continue
            if piece.kind == "hull":
                hull = trimesh.convex.convex_hull(piece.points)
            elif piece.kind == "sphere":
                hull = trimesh.creation.icosphere(subdivisions=1, radius=float(piece.size[0]))
            elif piece.kind == "box":
                hull = trimesh.creation.box(extents=2 * piece.size)
            else:
                hull = trimesh.creation.cylinder(radius=float(piece.size[0]), height=2 * float(piece.size[1]),
                                                 sections=PRISM_SIDES)
            normals = np.asarray(hull.face_normals)
            out.append(np.concatenate([normals, np.einsum("ij,ij->i", normals, hull.triangles[:, 0])[:, None]], 1))
        padded = np.zeros((len(out), max((len(p) for p in out), default=1), 4))
        padded[..., 3] = 1e9
        for k, p in enumerate(out):
            padded[k, :len(p)] = p
        _PLANES[shape] = torch.tensor(padded, dtype=torch.float32, device="cuda")
    return _PLANES[shape]


def vertices(shape) -> torch.Tensor:
    """(V, 3) a shape's triangle mesh's vertices, in its own frame, on the GPU. Cached per shape."""
    if shape not in _VERTICES:
        _VERTICES[shape] = torch.tensor(shape.visual[0], dtype=torch.float32, device="cuda")
    return _VERTICES[shape]


def overlaps(dynamic, scale, q, static=()) -> torch.Tensor:
    """(..., T, pairs) the depth (m) of the deepest overlap of each pair: every two dynamic shapes, then each dynamic
    shape with each static one. A pair's overlap is the deepest vertex of either one's triangle mesh inside the
    other's collision pieces. q (..., T, B, 7) world poses; scale (B,) or (..., B). Differentiable with respect to q
    and scale."""
    q = _torch(q)
    lead, (T, B) = q.shape[:-3], q.shape[-3:-1]
    s = _torch(scale).expand(*lead, B)[..., None, :].expand(*lead, T, B).reshape(-1, B)          # (N, B)
    q = q.reshape(-1, B, 7)
    R, p = _rotation(torch.nn.functional.normalize(q[..., 3:], dim=-1)), q[..., :3]
    world = [torch.einsum("nij,vj->nvi", R[:, i], vertices(sh)) * s[:, i, None, None] + p[:, i, None]
             for i, sh in enumerate(dynamic)]                                                   # (N, V, 3) each
    out = []
    for i in range(B):                                   # dynamic pairs: the deeper of i inside j and j inside i
        for j in range(i + 1, B):
            out.append(torch.maximum(_inside(world[i], planes(dynamic[j]), R[:, j], p[:, j], s[:, j]),
                                     _inside(world[j], planes(dynamic[i]), R[:, i], p[:, i], s[:, i])))
    eye, zero, one = torch.eye(3, device="cuda").expand(len(q), 3, 3), torch.zeros(len(q), 3, device="cuda"), \
        torch.ones(len(q), device="cuda")
    for sh in static:                                    # static shapes are in the world, at scale 1
        points = vertices(sh).expand(len(q), -1, -1)
        for i in range(B):
            out.append(torch.maximum(_inside(world[i], planes(sh), eye, zero, one),
                                     _inside(points, planes(dynamic[i]), R[:, i], p[:, i], s[:, i])))
    depth = torch.stack(out, -1) if out else torch.zeros((len(q), 0), device="cuda")
    return depth.reshape(*lead, T, -1)


def lowest_points(dynamic, scale, q, floor=(0.0, 0.0, 1.0, 0.0)) -> torch.Tensor:
    """(..., T, B) the height above the floor (a plane's (n, c), the solid n . x <= c; default z = 0) of each dynamic
    shape's lowest collision point: exact for primitives, the lowest vertex for hulls. q (..., T, B, 7) world poses;
    scale (B,) or (..., B). Differentiable with respect to q and scale."""
    q = _torch(q)
    lead, (T, B) = q.shape[:-3], q.shape[-3:-1]
    s = _torch(scale).expand(*lead, B)[..., None, :]                                        # (..., 1, B)
    n = torch.tensor(np.asarray(floor[:3], dtype=np.float64), dtype=torch.float32, device="cuda")
    R = _rotation(torch.nn.functional.normalize(q[..., 3:], dim=-1))
    up = torch.einsum("...ji,j->...i", R, n)                                                 # the normal in body axes
    reach = []                                           # how far below its origin each shape reaches, at scale 1
    for i, shape in enumerate(dynamic):
        r = None
        for piece in shape.collision:
            u = up[..., i, :]
            if piece.kind == "sphere":
                d = torch.full_like(u[..., 0], float(piece.size[0]))
            elif piece.kind == "box":
                d = (u.abs() * torch.tensor(piece.size, dtype=torch.float32, device="cuda")).sum(-1)
            elif piece.kind == "cylinder":
                radius, half = (float(x) for x in piece.size)
                d = half * u[..., 2].abs() + radius * (1 - u[..., 2] ** 2).clamp(min=1e-12).sqrt()
            else:
                d = -(u @ torch.tensor(piece.points, dtype=torch.float32, device="cuda").T).amin(-1)
            r = d if r is None else torch.maximum(r, d)
        reach.append(r)
    return q[..., :3] @ n - float(floor[3]) - torch.stack(reach, -1) * s


def _inside(points, planes, R, p, s):
    """(N,) how deep the deepest of `points` (N, V, 3), world frame, lies inside any of an object's pieces
    `planes` (K, P, 4), the object at rotations R (N, 3, 3), positions p (N, 3) and scales s (N,); 0 if none is
    inside. The deepest point and its piece are found without gradients; only that point is scored with them."""
    N = points.shape[0]
    local = torch.einsum("nji,nvj->nvi", R, points - p[:, None])                # into the object's frame
    n, d = planes[..., :3], planes[..., 3]
    with torch.no_grad():
        deepest = torch.full(local.shape[:2], -float("inf"), device=local.device)
        which = torch.zeros(local.shape[:2], dtype=torch.long, device=local.device)
        for k in range(len(planes)):                     # piece by piece, to bound the memory
            depth = -(torch.einsum("nvi,pi->nvp", local, n[k]) - d[k] * s[:, None, None]).amax(-1)
            which = torch.where(depth > deepest, torch.full_like(which, k), which)
            deepest = torch.maximum(depth, deepest)
        v_star = deepest.argmax(dim=1)
        k_star = which[torch.arange(N), v_star]
    x = local[torch.arange(N), v_star]
    signed = (torch.einsum("ni,npi->np", x, n[k_star]) - d[k_star] * s[:, None]).amax(-1)
    return torch.relu(-signed)


def _torch(a):
    """`a` as a float32 CUDA tensor, keeping its gradients if it is one."""
    if torch.is_tensor(a):
        return a.to(device="cuda", dtype=torch.float32)
    return torch.tensor(np.asarray(a, dtype=np.float64), dtype=torch.float32, device="cuda")


def _rotation(quat):
    """Rotation matrices (..., 3, 3) of unit quaternions (..., 4) (x, y, z, w). Torch, differentiable."""
    x, y, z, w = quat.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(*quat.shape[:-1], 3, 3)
