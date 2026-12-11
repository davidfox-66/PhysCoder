"""Geometry shared by steps: a shape's outline and convex hull, the gap between two hulls, and a body's hull placed
along its poses. Plain helpers, no steps."""
import itertools

import numpy as np
import trimesh
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation


def outline(shape):
    """(n, 3) points whose convex hull holds the shape's collision pieces, in its own frame: hulls' points, a box's
    corners, and points round a sphere or a cylinder, pushed out so that their hull holds it."""
    points = []
    for p in shape.collision:
        if p.kind == "hull":
            points.append(p.points)
        elif p.kind == "box":
            points.append(np.array(list(itertools.product(*[(-h, h) for h in p.size]))))
        elif p.kind == "sphere":
            v = trimesh.creation.icosphere(subdivisions=2).vertices
            points.append(v * p.size[0] / (-ConvexHull(v).equations[:, 3]).min())
        elif p.kind == "cylinder":
            n = 32
            ring = np.stack([np.cos(2 * np.pi * np.arange(n) / n), np.sin(2 * np.pi * np.arange(n) / n)], 1)
            ring *= p.size[0] / np.cos(np.pi / n)
            points.append(np.concatenate([np.c_[ring, np.full(n, h)] for h in (-p.size[1], p.size[1])]))
    return np.concatenate(points)


def hull(points):
    """The convex hull of `points` (n, 3): (its vertices (k, 3), its faces' outward normals (m, 3), their offsets (m,)),
    a point x inside it when normal . x <= offset for every face."""
    try:
        h = ConvexHull(points)
    except QhullError:                                     # flat or nearly so
        h = ConvexHull(points, qhull_options="QJ")
    return points[h.vertices], h.equations[:, :3], -h.equations[:, 3]


def gap(a, b):
    """A lower bound on the distance between two convex hulls, each as `hull` gives it: the widest gap between them
    along either one's face normals (negative: they overlap)."""
    (va, na, da), (vb, nb, db) = a, b
    return max(((na @ vb.T).min(1) - da).max(), ((nb @ va.T).min(1) - db).max())


def placed(shape, scale, poses):
    """A body's hull (`hull(outline(shape))`, at `scale`) at each of `poses` ((T, 7), world): a list of hulls, as
    `hull` gives them."""
    (v, n, d), q = hull(outline(shape)), np.asarray(poses, dtype=np.float64)
    R = Rotation.from_quat(q[:, 3:]).as_matrix()
    return [(scale * v @ R[t].T + q[t, :3], n @ R[t].T, scale * d + n @ R[t].T @ q[t, :3]) for t in range(len(q))]
