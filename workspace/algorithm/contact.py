"""Contact rescaling, for a body seen touching fitted geometry: its scale corrected after tracking, from where it touches.

Registration (scale.py) takes a body's distance from the observed depth, which says well how a surface is shaped but
less well how far away it is. A body's silhouettes stay the same when it moves along the camera's rays and grows by the
same factor, so a contact can set that factor instead: a body resting on, or touching, geometry fitted before it (a
surface, a static body, or a body placed already) sits where it meets that geometry. Which body touches what, and when,
is for you to say by looking at the frames, not from Z's points (a body's segmented points can be off, and a contact
read from them inherits the error it should correct): `CONTACTS` in reconstruct.py. A static surface or body if the body
touches one; failing that, a moving body whose own scale a contact set. Pick observations where the touch is plain to
see and the body is seen whole.

1. The touch (`touch_factor`): at a contact observation, the body as tracked, moved along the camera's rays and scaled
   with them (a factor k about the camera's centre), first touches the geometry where, along a ray through its mask, a
   point of its mesh reaches the geometry's surface drawn there. k is the CONTACT_PERCENTILE-th percentile of those
   ratios over the mesh's points that fall inside its mask. The body is taken to be in front of the geometry, on the
   camera's side.
2. The factor (`rescale`): kappa, the smallest k over the contact's observations, so the body touches the geometry and
   penetrates it at none of them. The body's scale is multiplied by kappa and its whole track moved along the rays,
   p_t <- c_t + kappa (p_t - c_t) with c_t the camera's centre; its orientations stay.
3. The depth (`with_depth`): the body's observed depth is scaled by kappa too (Z's points in its masks moved the same
   way, a `rescale.ZView`), so later steps compare depth consistently.

The step, one call per listed body after it is tracked: `rescale(Z, body, scale, poses, camera, contact, surfaces)`,
with scale's scale, pose's poses ((T, 7), world), surfaces' camera, the body's contact {"frames": [observations],
"surface": label}, and `surfaces`, the fitted geometry (`geometry` builds it): a list of {"label", "shape" (a
physcoder.scene.Shape), "scale" and "poses" ((T, 7), world) for a body, None for a static shape already in place}.
A surface's label is surfaces' patch label (the ground's is Z's support), a static body's or a body's. It returns
(scale, poses, kappa), or None when kappa is outside K_RANGE (the contact was wrong, or the registration was), and
reconstruct.py then keeps registration's scale. `order` is the order to fit bodies in, so each body's surface is fitted
before it.

Diagnostics: "surface", "k" per contact observation, "kappa", "scale", "n_points" per observation (mesh points inside
the mask), and "look": the paths of three images of the body at its first contact observation after rescaling
(`looks`), to open with the Read tool.
"""
import numpy as np
import torch
import trimesh
from scipy import ndimage
from scipy.spatial.transform import Rotation

from physcoder.record import folder, note, step
from physcoder.scene import SceneModel, Shape
from . import looks
from .rescale import ZView

CONTACT_PERCENTILE = 1.0
"""The percentile of the per-point ratios taken as k: 0 is the very first touch, a little above it ignores a few
stray points (a mask edge over another surface)."""

K_RANGE = (1 / 3, 3.0)
"""A contact's kappa outside this range is refused: the body would move by a factor more than this along its rays."""


def geometry(statics, Z, scales, poses):
    """The fitted geometry a body can touch, as `rescale` takes it: surfaces' static shapes, then each fitted body in
    `poses` ({label: (T, 7) world}) with its scale."""
    out = [{"label": s.label, "shape": s, "scale": None, "poses": None} for s in statics]
    shapes = {s.label: s for s in Z.shapes()}
    for b, P in poses.items():
        out.append({"label": b, "shape": shapes[b], "scale": float(scales[b]), "poses": np.asarray(P, float)})
    return out


def order(Z, contacts):
    """Z's bodies in the order to fit them: the static bodies first, then each moving body once the body its contact
    names (if any) is placed; bodies left in a loop of contacts come last."""
    out = list(Z.scenery)
    rest = [b for b in Z.bodies if b not in out]
    while rest:
        ready = [b for b in rest if b not in contacts or contacts[b]["surface"] not in rest or contacts[b]["surface"] == b]
        if not ready:
            return out + rest
        out += ready
        rest = [b for b in rest if b not in ready]
    return out


def frames_of(contact):
    """A contact's observations: its "frames", or its one "frame"."""
    return [int(f) for f in contact.get("frames", [contact.get("frame")]) if f is not None]


def _at(piece, f):
    """The piece's (vertices (V, 3), faces) in the world at observation f; None where a body is unposed."""
    V, F = piece["shape"].visual
    if piece["poses"] is None:
        return V, F
    q = piece["poses"][f]
    if not np.isfinite(q).all():
        return None
    return piece["scale"] * V @ Rotation.from_quat(q[3:]).as_matrix().T + q[:3], F


def touch_factor(Z, body, shape, scale, pose, camera, frame, piece):
    """(k, n): the factor along the camera's rays, about its centre, at which the body (`scale`, `pose` (7,) world at
    `frame`) first touches the piece, and how many of its mesh points inside its mask gave a ratio."""
    at = _at(piece, frame)
    if at is None or not np.isfinite(pose).all():
        return None, 0
    drawn_as = Shape(piece["label"] + "~", at, [], static=False)
    model = SceneModel([drawn_as], {drawn_as.label: 1.0}, camera.at([frame]),
                       poses={drawn_as.label: np.array([[0, 0, 0, 0, 0, 0, 1.0]])})
    with torch.no_grad():
        zbuf = model(soft=False)["depth"][0].cpu().numpy()                 # (H, W) the piece's depth, 0 where it isn't drawn
    mesh = trimesh.Trimesh(*shape.visual, process=False)
    V = np.concatenate([mesh.vertices, trimesh.sample.sample_surface(mesh, 4000, seed=0)[0]])
    E = np.asarray(camera.extrinsics, dtype=np.float64)[frame]
    X = (scale * V @ Rotation.from_quat(pose[3:]).as_matrix().T + pose[:3]) @ E[:3, :3].T + E[:3, 3]   # camera frame
    K = np.asarray(camera.intrinsics)[frame]
    z = X[:, 2]
    u = X @ K.T
    with np.errstate(divide="ignore", invalid="ignore"):
        px, py = np.round(u[:, 0] / z), np.round(u[:, 1] / z)
    H, W = zbuf.shape
    inside = (z > 0) & np.isfinite(px) & np.isfinite(py) & (px >= 0) & (px < W) & (py >= 0) & (py < H)
    px, py = np.where(inside, px, 0).astype(int), np.where(inside, py, 0).astype(int)
    mask = ndimage.binary_dilation(np.asarray(Z.masks(body)[frame]), iterations=2)
    inside &= mask[py, px]
    zs = np.where(inside, zbuf[py, px], 0.0)
    ok = inside & (zs > 0)
    if ok.sum() < 5:
        return None, int(ok.sum())
    return float(np.percentile(zs[ok] / z[ok], CONTACT_PERCENTILE)), int(ok.sum())


def centres(camera):
    """(T, 3) the camera's centre at each observation, world."""
    E = np.asarray(camera.extrinsics, dtype=np.float64)
    return -np.einsum("tji,tj->ti", E[:, :3, :3], E[:, :3, 3])


@step
def rescale(Z, body, scale, poses, camera, contact, surfaces):
    """(scale, poses, kappa) from `contact` ({"frames", "surface"}), or None if kappa is outside K_RANGE."""
    piece = next((p for p in surfaces if p["label"] == contact["surface"]), None)
    if piece is None:
        raise ValueError(f"{body}'s contact names {contact['surface']!r}, which isn't fitted yet; the fitted geometry is "
                         f"{[p['label'] for p in surfaces]}")
    P = np.asarray(poses, dtype=np.float64)
    shape = next(x for x in Z.shapes() if x.label == body)
    found = {f: touch_factor(Z, body, shape, scale, P[f], camera, f, piece) for f in frames_of(contact)}
    ks = [k for k, _ in found.values() if k is not None]
    kappa = min(ks) if ks else None
    note("surface", piece["label"])
    note("k", {f: None if k is None else round(k, 3) for f, (k, _) in found.items()})
    note("n_points", {f: n for f, (_, n) in found.items()})
    note("kappa", None if kappa is None else round(kappa, 3))
    if kappa is None or not (K_RANGE[0] <= kappa <= K_RANGE[1]):
        return None
    c = centres(camera)
    out = P.copy()
    out[:, :3] = c + kappa * (P[:, :3] - c)                                  # NaN rows stay NaN
    note("scale", round(kappa * scale, 4))
    first = next(f for f in frames_of(contact) if np.isfinite(out[f]).all())
    seen_as = np.asarray(camera.extrinsics)[first] @ _matrix(out[first])
    note("look", looks.look(Z, body, kappa * scale, seen_as, camera, first, folder(), f"{body}_contact",
                            f"contact step (on {piece['label']})"))
    return kappa * scale, out, kappa


def _matrix(q):
    """(4, 4) the pose q (7,) as a matrix."""
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = Rotation.from_quat(q[3:]).as_matrix(), q[:3]
    return M


class ContactZ(ZView):
    """Z with each listed body's observed depth scaled by its kappa: the points in its masks moved along the camera's
    rays, p <- c_t + kappa (p - c_t)."""

    _own = ("base", "factors")

    def __init__(self, base, factors: dict):
        if isinstance(base, ContactZ):                   # one view, the factors combined
            factors = {**base.factors, **{b: base.factors.get(b, 1.0) * k for b, k in factors.items()}}
            base = base.base
        self.base, self.factors = base, {b: float(k) for b, k in factors.items()}

    @property
    def points(self):
        if "_cache_points" not in self.__dict__:
            p = np.array(self.base.points, dtype=np.float32)
            c = centres(self.base.camera).astype(np.float32)
            for b, k in self.factors.items():
                m = np.asarray(self.base.masks(b))
                for t in np.flatnonzero(m.any((1, 2))):
                    p[t][m[t]] = c[t] + np.float32(k) * (p[t][m[t]] - c[t])
            p.flags.writeable = False
            self._cache_points = p
        return self._cache_points


def with_depth(Z, factors):
    """Z with each body's observed depth scaled by its factor ({body: kappa}); Z itself if there are none."""
    return ContactZ(Z, factors) if factors else Z
