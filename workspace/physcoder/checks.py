"""The checks a reconstruction must pass before it is scored."""
from __future__ import annotations

import numpy as np
import trimesh

from .scene import Reconstruction


def check(Z, rec: Reconstruction) -> None:
    """Refuse a reconstruction E can't score: the wrong objects or meshes, or values that aren't finite."""
    if not isinstance(rec, Reconstruction):
        raise TypeError(f"E takes a physcoder.scene.Reconstruction, got {type(rec).__name__}")
    dynamic = [s for s in rec.shapes if not s.static]
    labels = [s.label for s in dynamic]
    fixed = [s.label for s in rec.shapes if s.static and s.label in Z.bodies]
    if labels != [b for b in Z.bodies if b in labels] or len(set(labels)) != len(labels):
        raise ValueError(f"the reconstruction's dynamic objects {labels} must be among Z's bodies, in Z's order: "
                         f"{Z.bodies}")
    missing = [b for b in Z.bodies if b not in labels and b not in fixed]
    if missing:
        raise ValueError(f"Z's bodies {missing} are neither dynamic nor static objects of the reconstruction: every "
                         f"body is one or the other")
    held = [b for b in fixed if b in Z.scored]
    if held:
        raise ValueError(f"{held}: E scores Z's dynamic bodies, which must be simulated, not held still")
    if len(fixed) != len(set(fixed)) or set(fixed) & set(labels):
        raise ValueError(f"each of Z's bodies is one object of the reconstruction; {fixed} repeats one")
    for s in dynamic:
        mesh = trimesh.load(Z.mesh_path(s.label), process=False, force="mesh")
        if s.visual[0].shape != mesh.vertices.shape or not np.allclose(s.visual[0], mesh.vertices):
            raise ValueError(f"{s.label}: E draws Z's unit meshes; the shape's visual mesh must be Z's")
        scale = rec.scales.get(s.label)
        if scale is None or not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"{s.label}: the scale must be finite and positive, got {scale}")
        q, qd = (np.asarray(a, dtype=np.float64) for a in rec.states[s.label])
        if not (np.isfinite(q).all() and np.isfinite(qd).all()):
            raise ValueError(f"{s.label}: the initial state has values that aren't finite")
        if abs(np.linalg.norm(q[3:]) - 1) > 1e-3:
            raise ValueError(f"{s.label}: the initial quaternion must have unit length (x, y, z, w), got {q[3:]}")
    cam = rec.camera
    if len(cam) != Z.n_obs or (cam.height, cam.width) != (Z.height, Z.width):
        raise ValueError(f"the camera covers {len(cam)} observations at {cam.height}x{cam.width}; "
                         f"Z has {Z.n_obs} at {Z.height}x{Z.width}")
    if not (np.isfinite(cam.intrinsics).all() and np.isfinite(cam.extrinsics).all()):
        raise ValueError("the camera has values that aren't finite")
    down = np.asarray(rec.down, dtype=np.float64)
    if down.shape != (3,) or not np.isfinite(down).all() or np.linalg.norm(down) == 0:
        raise ValueError(f"down, the direction gravity pulls, must be a finite, non-zero 3-vector, got {rec.down}")
