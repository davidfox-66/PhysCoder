"""Step 6, collision: every object's collision geometry, as the simulator and E will collide it.

Each body collides as Z gives it (`Z.shapes`: its mesh's convex pieces by CoACD at the simulator's
collision_threshold). With `hold` (HOLD_STATIC by default), a body Z marks static (`Z.body(label).role` "static",
scenery given as a mesh) is held still (`Shape.fixed`) at its scale and its typical pose over the clip (`typical_pose`,
from extrapolate's poses): it never moves, its materials are still fitted, and E scores it where it is held.

The step, one call per body: `shape(Z, body, scale, poses, hold)`, with vis_ref_glob's scale and extrapolate's poses
for the body. Returns the body's physcoder.scene.Shape. `in_order(bodies, surfaces)` lists the scene's shapes as the
simulator takes them: the dynamic bodies, then the bodies held still (each in Z's order), then surfaces' surfaces.

Diagnostics: "pieces", the body's collision pieces; "held", whether it is held still.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from physcoder.record import note, step

HOLD_STATIC = True
"""Hold Z's static bodies still; False simulates them as bodies, free to move:
`shape`'s default."""


def typical_pose(poses):
    """(7,) a pose for the whole clip from poses (T, 7): the median position and the mean orientation."""
    P = np.asarray(poses, dtype=np.float64)
    P = P[np.isfinite(P).all(1)]
    return np.concatenate([np.median(P[:, :3], 0), Rotation.from_quat(P[:, 3:]).mean().as_quat()])


@step
def shape(Z, body, scale, poses, hold=HOLD_STATIC):
    """The body's shape: Z's, or held still at `scale` and its typical pose over `poses` (T, 7) if `hold` and Z marks
    it static."""
    given = next(s for s in Z.shapes() if s.label == body)
    held = bool(hold) and Z.body(body).role == "static"
    out = given.fixed(scale, typical_pose(poses)) if held else given
    note("pieces", len(out.collision))
    note("held", held)
    return out


def in_order(bodies, surfaces):
    """The scene's shapes as the simulator takes them: the dynamic bodies, then those held still, then the surfaces."""
    return [s for s in bodies if not s.static] + [s for s in bodies if s.static] + list(surfaces)
