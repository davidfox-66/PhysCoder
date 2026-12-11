"""Step 1, surfaces: the static flat surfaces Z gives as masks only (a floor, a wall, a board, a table top), in Z's own
frame (world_raw). The gravity step later fixes the world frame from the ground (gravity.world).

1. Planes, from each object's masked points (world_raw; masks shrunk by EDGE_PX, at most SAMPLE points): the ground (Z's
   support, or GROUND) is one plane fitted by RANSAC (`ground_plane`: RANSAC_THRESHOLD, RANSAC_ITERATIONS, then a
   least-squares plane through its inliers). Every other surface is its largest flat patch (`flat_patches`: Open3D's
   planar patch detection, flat regions grown from cells tested with robust statistics, each spatially connected with
   its own extent, so stray points near a plane don't stretch a patch). Each plane's front is the side the camera sees
   it from; the solid is behind it.
2. Shapes (`surface_shape`): the ground collides as its unbounded plane (a "plane" piece, n . x <= c, n out of its
   front), drawn as a square of HALF_EXTENT centred on its points' extent on the plane (the world frame's origin, once
   gravity.world fixes it); every other surface as one thin convex prism, its outline (the convex hull of its patch's
   points projected onto its plane) extruded THICKNESS behind its front.

The step is `fit(Z)`.
Returns:
- surfaces (a list of static physcoder.scene.Shapes, world_raw): the ground first, then the other surfaces;
- camera (physcoder.scene.Camera): Z's camera.

Diagnostics: "surfaces", per surface: `share` (of its object's points on its plane), `rms` (their distance to it, scene depths),
`spread` (its points' extent over its object's points': low, the fit rests on one small part), `tilt_deg` (from the
ground), `size` (its outline's extent, scene depths); "heights", each body's height above the ground at its first masked
observation (negative: below it, the ground's normal the wrong way).
"""
import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial import ConvexHull
from threadpoolctl import threadpool_limits

from physcoder.record import note, step
from physcoder.scene import Camera, Piece, Shape

SOURCES = None
"""The objects whose masked points are fitted with flat patches; None: `Z.surfaces`, the objects Z gives as masks only (the
support, what the bodies stand on, first)."""

GROUND = None
"""The label of the source that is the ground, the world frame's plane z = 0; None: the first source (the support, by
default)."""

RANSAC_THRESHOLD, RANSAC_ITERATIONS = 0.01, 1000
"""The ground's RANSAC: a point is an inlier within this distance of the plane (scene depths), and this many samples are
tried. Raise the threshold for noisier depth; lower it when the plane tilts towards other surfaces in the support's mask."""

MAX_PATCHES, MIN_SHARE = 4, 0.05
"""Planar patch detection keeps at most this many patches per object, each holding at least this share of its points;
the largest is the surface."""

DETECTION = {"normal_variance_deg": 10, "coplanarity_deg": 30, "outlier_ratio": 0.75, "knn": 30}
"""detect_planar_patches' settings, and the neighbours each point's normal is estimated from (knn).
- normal_variance_deg: how far the normals in a region may spread for it to count as flat. Lower it when two faces that
  meet at a shallow angle come out as one patch; raise it when one flat surface breaks into pieces or leaves many of its
  points outside every patch.
- coplanarity_deg: how far two flat regions' normals may differ for them to merge into one patch.
- outlier_ratio: the share of a region's points that may lie off its plane. Raise it for noisier depth.
- knn: raise it for noisier depth (smoother normals), lower it for small surfaces with few points."""

MIN_THICKNESS = 1e-3
"""Each detected patch's box is at least this share of its size thick before its points are taken: the box is as thin as
its points, so on exactly flat points rounding leaves them outside it."""

EDGE_PX = 2
"""Each mask is shrunk by this many pixels before its points are taken, since depth is least reliable at an object's edge.
Keep it at 2 or more; raise it when the depth blurs across edges over a wider band."""

SAMPLE = 100000
"""At most this many of an object's masked points are fitted (None: all). Lower it for speed; raise it when a surface's
small faces are missed."""

HALF_EXTENT = 10.0
"""The ground is drawn as a square of this half-extent (scene depths) around the world's origin, wider than any view."""

THICKNESS = 0.01
"""How deep (scene depths) the other patches' slabs reach behind their fronts."""


# 1. Flat patches

def masked_points(Z, label):
    """(n, 3) the object's masked points over every observation, world_raw, finite ones only: each mask shrunk by EDGE_PX
    first, then at most SAMPLE of them, chosen evenly at random (seeded). The camera is still, so
    the observations repeat the same surface; the sample keeps their average without the cost of every duplicate."""
    from scipy.ndimage import binary_erosion
    masks = np.asarray(Z.masks(label))
    points = np.concatenate([np.asarray(Z.points[f][binary_erosion(masks[f], iterations=EDGE_PX) if EDGE_PX else masks[f]],
                                        dtype=np.float64) for f in range(len(masks)) if masks[f].any()] or [np.zeros((0, 3))])
    points = points[np.isfinite(points).all(1)]
    if SAMPLE and len(points) > SAMPLE:
        points = points[np.random.default_rng(0).choice(len(points), SAMPLE, replace=False)]
    return points


def flat_patches(points, eye):
    """The flat patches in `points` (n, 3), largest first: Open3D's planar patch detection (`detect_planar_patches`,
    Araújo and Oliveira, Pattern Recognition 2020: the cloud split into cells, each tested for flatness with robust
    statistics, then neighbouring flat cells grown and merged), with the settings in DETECTION. Each detected box is a
    patch: the points inside it, its third axis the normal (as Open3D documents it). Its settings are angles, an outlier ratio and neighbour
    counts, so it needs no length in Z's units. `eye` (3,): the camera's centre; each patch's normal points to it. At most
    MAX_PATCHES, each holding at least MIN_SHARE of `points`.

    Returns a list of {"normal" (3,), "centre" (3,), "points" (m, 3) its points, "share" of `points`, "rms"}.
    """
    if len(points) < 3:
        return []
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    knn = o3d.geometry.KDTreeSearchParamKNN(knn=DETECTION["knn"])
    with threadpool_limits(limits=1, user_api="openmp"):
        cloud.estimate_normals(search_param=knn)
        boxes = cloud.detect_planar_patches(normal_variance_threshold_deg=DETECTION["normal_variance_deg"],
                                            coplanarity_deg=DETECTION["coplanarity_deg"],
                                            outlier_ratio=DETECTION["outlier_ratio"],
                                            min_plane_edge_length=0, min_num_points=0, search_param=knn)
    patches = []
    for box in boxes:
        axes, half = np.asarray(box.R), np.array(box.extent, dtype=np.float64) / 2
        half[2] = max(half[2], MIN_THICKNESS * half.max())       # an exactly flat patch's box is too thin to hold its points
        index = np.flatnonzero((np.abs((points - np.asarray(box.center)) @ axes) <= half).all(axis=1))
        if len(index) < max(3, MIN_SHARE * len(points)):
            continue
        inliers = points[index]
        normal = axes[:, 2]
        centre = inliers.mean(axis=0)
        if (eye - centre) @ normal < 0:
            normal = -normal                               # its front: the side the camera sees
        residual = (inliers - centre) @ normal
        patches.append({"normal": normal, "centre": centre, "points": inliers, "share": len(inliers) / len(points),
                        "rms": float(np.sqrt(np.mean(residual ** 2)))})
    patches.sort(key=lambda p: -len(p["points"]))
    return patches[:MAX_PATCHES]


def ground_plane(points, eye):
    """The ground's plane in `points` (n, 3) by RANSAC (Fischler and Bolles 1981; Open3D's `segment_plane`), refitted by
    least squares through its inliers; its normal points to `eye`. Returns a patch as `flat_patches` does."""
    if len(points) < 3:
        raise ValueError(f"the ground has {len(points)} masked points: too few for a plane")
    o3d.utility.random.seed(0)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    _, index = cloud.segment_plane(distance_threshold=RANSAC_THRESHOLD, ransac_n=3, num_iterations=RANSAC_ITERATIONS)
    inliers = points[np.asarray(index)]
    centre = inliers.mean(axis=0)
    normal = np.linalg.svd(inliers - centre, full_matrices=False)[2][2]
    if (eye - centre) @ normal < 0:
        normal = -normal
    residual = (inliers - centre) @ normal
    return {"normal": normal, "centre": centre, "points": inliers, "share": len(inliers) / len(points),
            "rms": float(np.sqrt(np.mean(residual ** 2)))}


def plane_axes(normal):
    """(3, 3) columns u, v, normal: two axes in the plane, then its normal."""
    seed = np.array([0.0, 0.0, 1.0]) if abs(normal[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(normal, seed)
    u /= np.linalg.norm(u)
    return np.stack([u, np.cross(normal, u), normal], 1)


# 2. Shapes

def origin(patch):
    """(3,) the middle of the patch's points' extent on its plane: the ground's centre, the world frame's origin."""
    axes = plane_axes(patch["normal"])
    local = (patch["points"] - patch["centre"]) @ axes[:, :2]
    return patch["centre"] + axes[:, :2] @ ((local.min(0) + local.max(0)) / 2)


def surface_shape(label, patch, ground):
    """A patch as a static shape, world_raw: the ground's unbounded plane, or a slab."""
    if ground:
        n, o = patch["normal"], origin(patch)
        axes = plane_axes(n)
        corners = o + HALF_EXTENT * np.array([[-1.0, -1, 0], [1, -1, 0], [-1, 1, 0], [1, 1, 0]]) @ axes.T
        return Shape(label, (corners, [[0, 1, 2], [1, 3, 2], [0, 2, 1], [1, 2, 3]]),
                     [Piece("plane", points=[*n, float(n @ o)])], static=True)
    points, normal = patch["points"], patch["normal"]
    axes = plane_axes(normal)
    flat = (points - points.mean(0)) @ axes[:, :2]
    outline = flat[ConvexHull(flat).vertices] @ axes[:, :2].T + points.mean(0)    # on the plane through its points
    slab = np.concatenate([outline, outline - THICKNESS * normal])
    hull = trimesh.convex.convex_hull(slab)
    return Shape(label, (hull.vertices, hull.faces), [Piece("hull", points=slab)], static=True)


@step
def fit(Z):
    """(surfaces, camera): the ground and every other source's surface as static shapes in Z's frame, the ground first,
    and Z's camera."""
    sources = list(Z.surfaces) if SOURCES is None else list(SOURCES)
    ground = sources[0] if GROUND is None else GROUND
    if ground not in sources:
        raise ValueError(f"GROUND is {GROUND!r}, but the sources are {sources}")
    E0 = np.asarray(Z.camera.extrinsics)[0]
    eye = -E0[:3, :3].T @ E0[:3, 3]                        # the camera's centre, world_raw
    found = []                                             # (label, patch, the source's points), the ground first
    for source in [ground] + [s for s in sources if s != ground]:
        points = masked_points(Z, source)
        if source == ground:
            found.append((source, ground_plane(points, eye), points))
            continue
        patches = flat_patches(points, eye)
        if not patches:
            raise ValueError(f"{source} has no flat patch among its {len(points)} masked points")
        found.append((source, patches[0], points))
    g = 0
    order = list(range(len(found)))
    shapes = [surface_shape(found[k][0], found[k][1], k == g) for k in order]
    n, c = found[g][1]["normal"], float(found[g][1]["normal"] @ origin(found[g][1]))
    notes = {}
    for k in order:
        label, patch, points = found[k]
        axes = plane_axes(patch["normal"])
        spread = np.hypot(*((patch["points"] - patch["centre"]) @ axes[:, :2]).std(0)) / \
            np.hypot(*((points - patch["centre"]) @ axes[:, :2]).std(0))
        local = (patch["points"] - patch["centre"]) @ axes[:, :2]
        notes[label] = {"share": round(patch["share"], 3), "rms": round(patch["rms"], 4), "spread": round(float(spread), 3),
                        "tilt_deg": round(float(np.degrees(np.arccos(np.clip(patch["normal"] @ found[g][1]["normal"], -1, 1)))), 1),
                        "size": np.round(local.max(0) - local.min(0), 3).tolist()}
    heights = {}
    for b in Z.bodies:                                     # each body's mean point at its first masked observation
        for f, mask in enumerate(np.asarray(Z.masks(b))):
            p = np.asarray(Z.points[f][mask], dtype=np.float64)
            p = p[np.isfinite(p).all(1)]
            if len(p):
                heights[b] = round(float(n @ p.mean(0) - c), 3)
                break
    note("surfaces", notes)
    note("heights", heights)
    camera = Camera(Z.camera.intrinsics, Z.camera.extrinsics, Z.height, Z.width)
    return shapes, camera
